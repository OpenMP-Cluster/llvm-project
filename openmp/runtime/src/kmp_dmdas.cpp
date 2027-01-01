#include <unordered_set>
/*
 * kmp_dmdas.cpp
 */

#include "kmp.h"
#include <queue>
#include <condition_variable>
#include "kmp_dmdas.h"
#include "kmp_ompc_comm_model.h"

#include <vector>
#include <unordered_map>
#include <deque>
#include <thread>
#include <chrono>
#include <cfloat>
#include <mutex>
#include <atomic>
#include <cmath>
#include <algorithm>
#include <fstream>
#include <sstream>
#include <string>
#include <cstdlib>
#include <dlfcn.h>
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

struct RuntimeWorker;
struct RuntimeNode;
struct RuntimeData;
struct RuntimeTransfer;

enum class PerfFeatureKind { DATA_BYTES, ITERATIONS, FLOPS, USER };

struct PerfFeature {
  PerfFeatureKind kind;
  double value;
};

struct PerfFeatures {
  std::vector<PerfFeature> values;

  void clear() { values.clear(); }

  void add(PerfFeatureKind kind, double value) {
    values.push_back({kind, value});
  }

  bool empty() const { return values.empty(); }

  double first_value() const {
    if (values.empty())
      return 0.0;

    return values[0].value;
  }
};

struct DMDASMapping {
  void *addr;
  kmp_int64 bytes;
  uint64_t type;
};

struct DMDASTask {

  int instance_id; // Unique identifier for this task instance in the current
                   // task graph.

  uintptr_t model_id =
      0; // Identifier of the performance model associated with this task.

  bool is_target_data_task = false;
  TargetOperation operation = TargetOperation::Unknown;
  std::vector<DMDASMapping> mappings;

  PerfFeatures perf_features; // Performance features associated with this task.

  kmp_int32 gtid; // Global thread ID of the thread that created the task.

  kmp_task_t *omp_task; // OpenMP task associated with this runtime task.

  kmp_taskdata_t *current_task; // Internal OpenMP task metadata.

  std::vector<kmp_depend_info_t>
      deps; // OpenMP dependency descriptors associated with the task.

  std::vector<size_t> dep_sizes; // Size in bytes of each dependency.

  std::vector<DMDASTask *>
      predecessors; // Tasks that must complete before this task becomes ready.

  std::vector<DMDASTask *>
      successors; // Tasks that depend on the completion of this task.

  std::atomic<int> remaining_dependencies; // Number of predecessors that have
                                           // not completed yet.

  bool submitted =
      false; // True once the task has been submitted to a DMDAS worker queue.

  bool completed = false; // True once the task execution has completed.

  RuntimeWorker *assigned_worker =
      nullptr; // Worker/device selected by DMDAS to execute this task.

  std::vector<RuntimeTransfer *>
      transfers; // Data transfers required before executing the task.

  /*
   * Async-transfer state.
   *
   * These fields are not used by the scheduler yet. They only describe
   * whether the data transfers associated with this task have been started
   * and whether all of them have completed.
   */
  std::atomic<int> pending_transfers{0};
  std::atomic<bool> transfers_started{false};
  std::atomic<bool> transfers_ready{false};

  double reserved_load = 0.0;

  double priority = 0.0; // Scheduling priority of the task.

  double bottom_level =
      0.0; // Bottom-level value used to prioritize tasks on the critical path.

  bool native_ready = false; // True when the task is ready according to the
                             // native OpenMP depedency mechanism.

  std::chrono::high_resolution_clock::time_point
      submit_time; // Time at which DMDAS submits the task to the OpenMP
                   // runtime.

  std::chrono::high_resolution_clock::time_point
      execution_start; // Time at which OpenMP actually starts executing the
                       // task.

  std::chrono::high_resolution_clock::time_point
      target_start; // Time at which the target region of the task starts
                    // executing on the device.

  bool submitted_to_openmp = false; // True once the task has been submitted to
                                    // the OpenMP runtime for execution.

  bool execution_started =
      false; // True once the OpenMP runtime has started executing the task.

  bool target_started = false; // True once the target region of the task has
                               // started executing on the device.
};

struct RuntimeNode {
  int id;

  std::vector<RuntimeWorker *> workers;

  /*
   * Directional communication model.
   *
   * For a source node S and destination node D:
   *
   *   transfer_time =
   *       S.latency[D.id] +
   *       bytes / S.bandwidth[D.id]
   */
  std::vector<ompc::CommunicationModel> communication;
};

static double transfer_time(RuntimeNode *src, RuntimeNode *dst, size_t bytes);

struct RuntimeWorker {
  int id;

  int device_id;

  // Raw OMPC/libomptarget device type:
  // 0 = UNKNOWN, 1 = CPU, 2 = CUDA, 3 = HSA.
  int device_type;

  RuntimeNode *node;

  size_t capacity = 1;
  size_t peak_active = 0;
  std::unordered_set<DMDASTask *> active_tasks;

  double available_time = 0.0;

  std::deque<DMDASTask *> ready_queue;
};

struct RuntimeCopy {
  RuntimeNode *node;

  enum State { INVALID, TRANSFERRING, VALID };

  State state = INVALID;
  uint64_t generation = 0;
};

struct RuntimeData {
  bool allocation_only = false;
  void *addr;

  size_t size;

  uint64_t generation = 0;
  std::vector<RuntimeCopy> copies;
};

struct RuntimeTransfer {
  RuntimeData *data = nullptr;
  void *addr = nullptr;
  size_t bytes = 0;
  uint64_t generation = 0;
  RuntimeNode *src = nullptr;
  RuntimeNode *dst = nullptr;

  double completion_time;

  std::atomic<bool> finished{false};

  RuntimeWorker *dma_worker = nullptr;

  bool submitted = false;

  bool started = false;

  enum RuntimeTransferState {
    TRANSFER_PENDING,
    TRANSFER_RUNNING,
    TRANSFER_FINISHED
  };

  std::atomic<RuntimeTransferState> state{TRANSFER_PENDING};
};

class RuntimeDataManager {
public:
  RuntimeData &get(void *addr, size_t size);

  bool has_known_valid_copy(void *addr, size_t bytes) const;

  bool has_remote_input(void *addr, size_t bytes,
                        RuntimeNode *dst) const;

  bool has_valid_copy(RuntimeData &, RuntimeNode *);

  RuntimeNode *source(RuntimeData &, RuntimeNode *);

  double transfer_cost(RuntimeData &, RuntimeNode *);

  void read(RuntimeData &, RuntimeNode *);

  void write(RuntimeData &, RuntimeNode *);

  void reset_copies();

private:
  std::unordered_map<void *, RuntimeData> data_map;
};

class RuntimeScheduler {
public:
  void submit(DMDASTask *);

  DMDASTask *pick_next(RuntimeWorker *);

  void task_completed(DMDASTask *);

  void recompute_priorities();

private:
  void prepare_transfers(RuntimeWorker *, DMDASTask *);
  void insert_sorted(RuntimeWorker *, DMDASTask *);

  double compute_bottom_level(DMDASTask *,
                              std::unordered_map<DMDASTask *, bool> &);

  void update_priorities();
};

class RuntimeExecutor {
public:
  void execute(RuntimeWorker *, DMDASTask *);
};

struct TransferKey {
  RuntimeData *data;
  RuntimeNode *src;
  RuntimeNode *dst;

  bool operator==(const TransferKey &other) const {
    return data == other.data && src == other.src && dst == other.dst;
  }
};

struct TransferKeyHash {
  size_t operator()(const TransferKey &key) const {
    size_t h1 = std::hash<void *>{}(key.data);
    size_t h2 = std::hash<void *>{}(key.src);
    size_t h3 = std::hash<void *>{}(key.dst);

    size_t seed = h1;

    seed ^= h2 + 0x9e3779b9 + (seed << 6) + (seed >> 2);

    seed ^= h3 + 0x9e3779b9 + (seed << 6) + (seed >> 2);

    return seed;
  }
};

class RuntimeTransferManager {
public:
  RuntimeTransfer *submit(RuntimeData *, RuntimeNode *, RuntimeNode *);

  void progress(RuntimeTransfer *);

  bool completed(RuntimeTransfer *);

  RuntimeTransfer *find(RuntimeData *, RuntimeNode *, RuntimeNode *);

  void clear_finished();

private:
  std::vector<RuntimeTransfer *> transfers;

  std::unordered_map<TransferKey, RuntimeTransfer *, TransferKeyHash>
      active_transfers;

  std::mutex transfers_mutex;
};

/*
 * Persistent transfer executor for DMDAS.
 *
 * Transfer threads are created once and reused to execute asynchronous
 * data transfers without blocking the scheduler.
 */
class RuntimeTransferExecutor {
public:
  RuntimeTransferExecutor() = default;

  ~RuntimeTransferExecutor() { stop(); }

  void start(size_t nthreads) {
    std::lock_guard<std::mutex> lock(queue_mutex);

    if (!threads.empty())
      return;

    stopping = false;

    for (size_t i = 0; i < nthreads; ++i) {
      threads.emplace_back([this]() { worker_loop(); });
    }
  }

  void stop() {
    {
      std::lock_guard<std::mutex> lock(queue_mutex);

      if (threads.empty())
        return;

      stopping = true;
    }

    queue_cv.notify_all();

    for (std::thread &thread : threads) {
      if (thread.joinable())
        thread.join();
    }

    threads.clear();

    {
      std::lock_guard<std::mutex> lock(queue_mutex);

      while (!queue.empty())
        queue.pop();

      stopping = false;
    }
  }

  void submit(DMDASTask *task) {
    if (task == nullptr)
      return;

    {
      std::lock_guard<std::mutex> lock(queue_mutex);
      queue.push(task);
    }

    queue_cv.notify_one();
  }

private:
  void worker_loop();

  std::queue<DMDASTask *> queue;
  std::mutex queue_mutex;
  std::condition_variable queue_cv;
  std::vector<std::thread> threads;
  bool stopping = false;
};

struct MultiRegressionModel {
  /*
   * Number of explanatory variables.
   *
   * Examples:
   *   ITERATIONS -> feature_count = 1
   *   M, N, K    -> feature_count = 3
   *
   * The beta_0 intercept is added automatically, so the system has
   * feature_count + 1 coefficients.
   */
  size_t feature_count = 0;

  /*
   * Number of observed samples.
   */
  int n = 0;

  /*
   * Sufficient statistics for linear regression:
   *
   *     y = beta_0 + beta_1*x1 + ... + beta_k*xk
   *
   * Accumulate:
   *
   *     XTX = X^T X
   *     XTy = X^T y
   *
   * This allows the model to be reconstructed without retaining
   * all samples in memory.
   */
  std::vector<double> xtx;
  std::vector<double> xty;

  /*
   * Computed coefficients.
   *
   * beta[0] = intercept
   * beta[1] = coefficient for feature 0
   * ...
   */
  std::vector<double> beta;

  /*
   * Sum of observed execution times, used as a fallback until enough
   * samples are available to determine the model.
   */
  double sy = 0.0;

  void initialize(size_t count) {
    if (feature_count != 0)
      return;

    feature_count = count;

    size_t dim = feature_count + 1;

    xtx.assign(dim * dim, 0.0);
    xty.assign(dim, 0.0);
    beta.assign(dim, 0.0);
  }

  /*
   * Solve the small linear system
   *
   *     A beta = b
   *
   * using Gaussian elimination with partial pivoting. Performance
   * models have few features, so a simple dense implementation suffices.
   */
  static bool solve_linear_system(std::vector<double> A, std::vector<double> b,
                                  std::vector<double> &solution) {
    const size_t dim = b.size();

    solution.assign(dim, 0.0);

    for (size_t col = 0; col < dim; ++col) {

      size_t pivot = col;

      for (size_t row = col + 1; row < dim; ++row) {
        if (fabs(A[row * dim + col]) > fabs(A[pivot * dim + col])) {
          pivot = row;
        }
      }

      if (fabs(A[pivot * dim + col]) < 1e-12)
        return false;

      if (pivot != col) {
        for (size_t j = 0; j < dim; ++j) {
          std::swap(A[col * dim + j], A[pivot * dim + j]);
        }

        std::swap(b[col], b[pivot]);
      }

      double divisor = A[col * dim + col];

      for (size_t j = col; j < dim; ++j)
        A[col * dim + j] /= divisor;

      b[col] /= divisor;

      for (size_t row = 0; row < dim; ++row) {

        if (row == col)
          continue;

        double factor = A[row * dim + col];

        for (size_t j = col; j < dim; ++j) {
          A[row * dim + j] -= factor * A[col * dim + j];
        }

        b[row] -= factor * b[col];
      }
    }

    solution = std::move(b);

    return true;
  }

  void update(const std::vector<double> &features, double y) {
    if (features.empty())
      return;

    initialize(features.size());

    /*
     * A model must always use the same number of features.
     */
    if (features.size() != feature_count)
      return;

    const size_t dim = feature_count + 1;

    /*
     * x = [1, f1, f2, ..., fk], where 1 represents the intercept.
     */
    std::vector<double> x(dim, 1.0);

    for (size_t i = 0; i < feature_count; ++i)
      x[i + 1] = features[i];

    n++;
    sy += y;

    for (size_t i = 0; i < dim; ++i) {

      xty[i] += x[i] * y;

      for (size_t j = 0; j < dim; ++j) {
        xtx[i * dim + j] += x[i] * x[j];
      }
    }

    /*
     * Il faut au minimum autant d'observations
     * que de coefficients.
     */
    if (n < static_cast<int>(dim))
      return;

    std::vector<double> solution;

    if (solve_linear_system(xtx, xty, solution)) {
      beta = std::move(solution);
    }
  }

  bool predict_strict(const std::vector<double> &features,
                      double &prediction) const {
    if (feature_count == 0 ||
        features.size() != feature_count)
      return false;

    const size_t dim = feature_count + 1;

    if (n < static_cast<int>(dim) ||
        beta.size() != dim ||
        !std::isfinite(sy) || sy <= 0.0)
      return false;

    bool has_model = false;

    for (double coefficient : beta) {
      if (!std::isfinite(coefficient))
        return false;

      if (std::abs(coefficient) > 1e-15)
        has_model = true;
    }

    if (!has_model)
      return false;

    double raw = beta[0];

    for (size_t i = 0; i < feature_count; ++i) {
      if (!std::isfinite(features[i]))
        return false;

      raw += beta[i + 1] * features[i];
    }

    if (!std::isfinite(raw) || raw <= 0.0)
      return false;

    prediction = raw;
    return true;
  }

  double predict(const std::vector<double> &features) const {
    if (n == 0)
      return 0.004;

    if (features.size() != feature_count)
      return sy / n;

    const size_t dim = feature_count + 1;

    /*
     * Tant que la régression n'est pas identifiable,
     * utiliser la moyenne observée.
     */
    if (n < static_cast<int>(dim))
      return sy / n;

    /*
     * beta peut encore être nul si X^T X était singulier
     * (par exemple toutes les observations identiques).
     */
    bool has_model = false;

    for (double value : beta) {
      if (fabs(value) > 1e-15) {
        has_model = true;
        break;
      }
    }

    if (!has_model)
      return sy / n;

    double prediction = beta[0];

    for (size_t i = 0; i < feature_count; ++i) {
      prediction += beta[i + 1] * features[i];
    }

    return std::max(prediction, 0.0);
  }
};

static size_t get_feature_signature(const PerfFeatures &features) {
  size_t seed = 0;

  for (const auto &feature : features.values) {

    size_t h = std::hash<int>{}(static_cast<int>(feature.kind));

    seed ^= h + 0x9e3779b9 + (seed << 6) + (seed >> 2);
  }

  return seed;
}

struct PerfModelKey {

  uintptr_t model_id;
  int worker_id;

  size_t feature_signature;
  size_t feature_count;

  bool operator==(const PerfModelKey &other) const {
    return model_id == other.model_id && worker_id == other.worker_id &&
           feature_signature == other.feature_signature &&
           feature_count == other.feature_count;
  }
};

struct PerfModelKeyHash {

  size_t operator()(const PerfModelKey &key) const {
    size_t h1 = std::hash<uintptr_t>{}(key.model_id);

    size_t h2 = std::hash<int>{}(key.worker_id);

    size_t h3 = std::hash<size_t>{}(key.feature_signature);

    size_t h4 = std::hash<size_t>{}(key.feature_count);

    size_t seed = h1;

    seed ^= h2 + 0x9e3779b9 + (seed << 6) + (seed >> 2);

    seed ^= h3 + 0x9e3779b9 + (seed << 6) + (seed >> 2);

    seed ^= h4 + 0x9e3779b9 + (seed << 6) + (seed >> 2);

    return seed;
  }
};

class PerformanceModel {
public:

  bool predict(uintptr_t model_id, int worker_id,
               const PerfFeatures &features,
               double &prediction);

  double compute_cost(DMDASTask *, RuntimeWorker *);

  double transfer_cost(RuntimeData *, RuntimeWorker *);

  void record_execution(DMDASTask *, RuntimeWorker *, double duration);

  int load(const char *path);
  int load_strict(const char *path);
  void save(const char *path);
  void save_sample(const char *path, DMDASTask *task, RuntimeWorker *worker,
                   double duration);

private:
  std::unordered_map<PerfModelKey, MultiRegressionModel, PerfModelKeyHash>
      models;

  struct ExecutionFeedback {
    std::vector<double> features;
    double mean_ratio = 1.0;
    size_t samples = 0;
  };

  std::unordered_map<PerfModelKey,
                     std::vector<ExecutionFeedback>,
                     PerfModelKeyHash> execution_feedback;
};

// Global variable

static std::vector<DMDASTask *> g_dmdas_tasks;

static std::unordered_map<void *, DMDASTask *> g_last_writer;
static std::unordered_map<void *, std::vector<DMDASTask *>> g_last_readers;

static std::unordered_map<kmp_task_t *, DMDASTask *> g_task_map;

static std::unordered_map<int32_t, DMDASTask *> g_task_id_map;

std::atomic<bool> scheduler_running(false);
std::atomic<bool> scheduler_pending(false);

static std::mutex dmdas_mutex;

static std::vector<RuntimeWorker> g_workers;

static RuntimeDataManager g_data_manager;
static RuntimeScheduler g_scheduler;
static RuntimeExecutor g_executor;
static PerformanceModel g_perf_model;

static std::vector<RuntimeNode> g_nodes;

static RuntimeTransferManager g_transfer_manager;

/*
 * Declared after g_transfer_manager so that it is destroyed first.
 * Its destructor stops and joins all persistent transfer threads.
 */
static RuntimeTransferExecutor g_transfer_executor;

static std::unordered_map<int, PerfFeatures> g_pending_perf_features;

static std::atomic<bool> g_perf_model_frozen{false};

static std::vector<size_t> g_compute_placement;

static size_t get_target_arg_size(DMDASTask *task,
                                  const kmp_depend_info_t &dep);

void RuntimeDataManager::reset_copies() {
  for (auto &entry : data_map) {
    entry.second.copies.clear();
    entry.second.allocation_only = false;
  }
}

static uintptr_t get_stable_model_id(void *outlined_fn_id) {
  if (outlined_fn_id == nullptr)
    return 0;

  Dl_info info{};

  if (dladdr(outlined_fn_id, &info) == 0 || info.dli_fbase == nullptr) {
    return reinterpret_cast<uintptr_t>(outlined_fn_id);
  }

  uintptr_t fn = reinterpret_cast<uintptr_t>(outlined_fn_id);

  uintptr_t base = reinterpret_cast<uintptr_t>(info.dli_fbase);

  uintptr_t offset = fn - base;

  return offset;
}

static std::string get_perf_model_dir() {
  const char *dir = getenv("OMPCLUSTER_PERF_MODEL_DIR");
  return dir != nullptr ? std::string(dir) : "";
}

static bool perf_samples_enabled() {
  const char *enabled = getenv("OMPCLUSTER_PERF_SAMPLES");
  return enabled != nullptr && strcmp(enabled, "1") == 0;
}

void __kmpc_dmdas_target_dispatched(int32_t task_id) {
  std::lock_guard<std::mutex> lock(dmdas_mutex);

  auto it = g_task_id_map.find(task_id);

  if (it == g_task_id_map.end())
    return;

  DMDASTask *task = it->second;

  task->target_start = std::chrono::high_resolution_clock::now();

  task->target_started = true;
}

int32_t __kmpc_dmdas_get_task_device(int32_t task_id) {
  std::lock_guard<std::mutex> lock(dmdas_mutex);

  auto it = g_task_id_map.find(task_id);

  if (it == g_task_id_map.end())
    return -1;

  DMDASTask *task = it->second;

  if (task == nullptr || task->assigned_worker == nullptr)
    return -1;

  return task->assigned_worker->device_id;
}

static std::vector<double> get_feature_values(const PerfFeatures &features) {
  std::vector<double> values;

  values.reserve(features.values.size());

  for (const auto &feature : features.values) {
    values.push_back(feature.value);
  }

  return values;
}

// The configured directory and its ancestors must be trusted.
// File names are fixed, and symlinks at the final component are rejected.
static int open_perf_directory(const char *dir) {
  if (dir == nullptr || dir[0] == '\0')
    return -1;

  int fd = open(dir, O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
  if (fd < 0)
    return -1;

  struct stat st;
  if (fstat(fd, &st) != 0 || !S_ISDIR(st.st_mode)) {
    close(fd);
    return -1;
  }

  return fd;
}

static int open_perf_file(int dirfd, const char *filename, int flags) {
  int fd = openat(dirfd, filename, flags | O_CLOEXEC | O_NOFOLLOW, 0600);
  if (fd < 0)
    return -1;

  struct stat st;
  if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
    close(fd);
    return -1;
  }

  return fd;
}

static bool write_perf_file(const char *dir, const char *filename,
                            const std::string &data, bool append) {
  int dirfd = open_perf_directory(dir);
  if (dirfd < 0)
    return false;

  int flags = O_WRONLY | O_CREAT | (append ? O_APPEND : 0);
  int fd = open_perf_file(dirfd, filename, flags);
  close(dirfd);

  if (fd < 0)
    return false;

  if (!append && ftruncate(fd, 0) != 0) {
    close(fd);
    return false;
  }

  const char *ptr = data.data();
  size_t remaining = data.size();

  while (remaining != 0) {
    ssize_t n = write(fd, ptr, remaining);
    if (n < 0 && errno == EINTR)
      continue;
    if (n <= 0) {
      close(fd);
      return false;
    }
    ptr += n;
    remaining -= static_cast<size_t>(n);
  }

  return close(fd) == 0;
}

static bool read_perf_file(const char *dir, std::string &contents) {
  int dirfd = open_perf_directory(dir);
  if (dirfd < 0)
    return false;

  int fd = open_perf_file(dirfd, "perf_models.dat", O_RDONLY);
  close(dirfd);

  if (fd < 0)
    return false;

  char buffer[4096];
  for (;;) {
    ssize_t n = read(fd, buffer, sizeof(buffer));
    if (n < 0 && errno == EINTR)
      continue;
    if (n < 0) {
      close(fd);
      return false;
    }
    if (n == 0)
      break;
    contents.append(buffer, static_cast<size_t>(n));
  }

  return close(fd) == 0;
}

void PerformanceModel::save(const char *path) {
  if (path == nullptr || path[0] == '\0')
    return;

  std::ostringstream file;

  file << "# OMPC DMDAS multidimensional performance models\n";
  file << "# format:\n";
  file << "# model_id worker_id feature_signature "
          "feature_count n sy "
          "xtx_count [xtx...] "
          "xty_count [xty...] "
          "beta_count [beta...]\n";

  for (const auto &entry : models) {

    const PerfModelKey &key = entry.first;

    const MultiRegressionModel &model = entry.second;

    file << std::hex << key.model_id << std::dec << " " << key.worker_id << " "
         << key.feature_signature << " " << key.feature_count << " " << model.n
         << " " << model.sy << " ";

    /*
     * X^T X
     */
    file << model.xtx.size();

    for (double value : model.xtx)
      file << " " << value;

    /*
     * X^T y
     */
    file << " " << model.xty.size();

    for (double value : model.xty)
      file << " " << value;

    /*
     * Regression coefficients.
     */
    file << " " << model.beta.size();

    for (double value : model.beta)
      file << " " << value;

    file << "\n";
  }

  if (!write_perf_file(path, "perf_models.dat", file.str(), false))
    fprintf(stderr, "PERF MODEL: cannot save model file\n");
}

void PerformanceModel::save_sample(const char *path, DMDASTask *task,
                                   RuntimeWorker *worker, double duration) {
  if (path == nullptr || path[0] == '\0')
    return;

  std::ostringstream file;

  /*
   * Format:
   *
   * model_id worker_id feature_count
   *   kind_0 value_0
   *   kind_1 value_1
   *   ...
   * duration
   *
   * Stored on a single line.
   *
   * Example:
   *
   * 11038 0 1 1 100000 0.000373
   *
   * means:
   *   model      = 0x11038
   *   worker     = 0
   *   nfeatures  = 1
   *   kind       = ITERATIONS (1)
   *   value      = 100000
   *   duration   = 373 us
   */
  file << std::hex << task->model_id << std::dec << " " << worker->id << " "
       << task->perf_features.values.size();

  for (const auto &feature : task->perf_features.values) {

    file << " " << static_cast<int>(feature.kind) << " " << feature.value;
  }

  file << " " << duration << "\n";

  if (!write_perf_file(path, "perf_samples.dat", file.str(), true))
    fprintf(stderr, "PERF SAMPLE FILE: cannot save sample\n");
}

// Strict loading is opt-in to preserve historical training behaviour.
static bool perf_model_strict_enabled() {
  const char *value = getenv("OMPCLUSTER_PERF_MODEL_STRICT");

  if (value == nullptr || std::string(value) == "0")
    return false;

  if (std::string(value) == "1")
    return true;

  fprintf(stderr,
          "PERF MODEL: invalid OMPCLUSTER_PERF_MODEL_STRICT\n");
  std::abort();
}

static void validate_strict_perf_configuration() {
  if (!perf_model_strict_enabled())
    return;

  const char *training = getenv("OMPCLUSTER_PERF_MODEL_TRAINING");

  if (training != nullptr && strcmp(training, "0") != 0) {
    fprintf(stderr,
            "PERF MODEL STRICT: training is not permitted\n");
    std::abort();
  }

  const char *dir = getenv("OMPCLUSTER_PERF_MODEL_DIR");

  if (dir == nullptr || dir[0] == '\0') {
    fprintf(stderr,
            "PERF MODEL STRICT: model directory is required\n");
    std::abort();
  }
}

int PerformanceModel::load_strict(const char *path) {
  constexpr size_t MaxFeatures = 64;

  std::string contents;

  if (!read_perf_file(path, contents)) {
    fprintf(stderr, "PERF MODEL STRICT: cannot read model file\n");
    return 0;
  }

  // Do not mutate the active model until every entry is validated.
  decltype(models) staged;

  std::istringstream file(contents);
  std::string line;
  size_t line_number = 0;

  auto reject = [&](const char *reason) -> int {
    fprintf(stderr,
            "PERF MODEL STRICT: line=%zu rejected: %s\n",
            line_number, reason);
    return 0;
  };

  while (std::getline(file, line)) {
    ++line_number;

    const size_t first = line.find_first_not_of(" \t\r");

    if (first == std::string::npos || line[first] == '#')
      continue;

    std::istringstream iss(line);

    PerfModelKey key{};
    MultiRegressionModel model{};

    size_t xtx_count = 0;
    size_t xty_count = 0;
    size_t beta_count = 0;

    if (!(iss >> std::hex >> key.model_id >> std::dec
              >> key.worker_id >> key.feature_signature
              >> key.feature_count >> model.n >> model.sy
              >> xtx_count))
      return reject("invalid header");

    if (key.model_id == 0 || key.worker_id < 0)
      return reject("invalid model identity");

    if (key.feature_count == 0 ||
        key.feature_count > MaxFeatures)
      return reject("invalid feature count");

    const size_t dim = key.feature_count + 1;

    if (model.n < static_cast<int>(dim))
      return reject("insufficient observations");

    if (!std::isfinite(model.sy) || model.sy <= 0.0)
      return reject("invalid duration sum");

    if (xtx_count != dim * dim)
      return reject("invalid XTX dimensions");

    model.feature_count = key.feature_count;

    model.xtx.resize(xtx_count);

    for (double &value : model.xtx) {
      if (!(iss >> value) || !std::isfinite(value))
        return reject("invalid XTX value");
    }

    if (!(iss >> xty_count) || xty_count != dim)
      return reject("invalid XTy dimensions");

    model.xty.resize(xty_count);

    for (double &value : model.xty) {
      if (!(iss >> value) || !std::isfinite(value))
        return reject("invalid XTy value");
    }

    if (!(iss >> beta_count) || beta_count != dim)
      return reject("invalid beta dimensions");

    model.beta.resize(beta_count);

    bool has_model = false;

    for (double &value : model.beta) {
      if (!(iss >> value) || !std::isfinite(value))
        return reject("invalid regression coefficient");

      if (std::abs(value) > 1e-15)
        has_model = true;
    }

    if (!has_model)
      return reject("missing fitted coefficients");

    iss >> std::ws;

    if (!iss.eof())
      return reject("unexpected trailing data");

    // The intercept column consists of ones.
    if (model.xtx[0] != static_cast<double>(model.n))
      return reject("inconsistent observation count");

    // Verify that the regression system is identifiable.
    // Preserve the original stored coefficients.
    std::vector<double> solution;

    if (!MultiRegressionModel::solve_linear_system(
            model.xtx, model.xty, solution))
      return reject("singular regression system");

    for (double value : solution) {
      if (!std::isfinite(value))
        return reject("non-finite regression solution");
    }

    if (!staged.emplace(key, std::move(model)).second)
      return reject("duplicate model key");
  }

  if (staged.empty())
    return reject("empty model");

  const int loaded = static_cast<int>(staged.size());

  models.swap(staged);

  printf("PERF MODEL STRICT: loaded %d entries\n", loaded);

  return loaded;
}

int PerformanceModel::load(const char *path) {
  if (perf_model_strict_enabled())
    return load_strict(path);

  if (path == nullptr || path[0] == '\0')
    return 0;

  std::string contents;
  if (!read_perf_file(path, contents)) {
    printf("PERF MODEL: no existing model file\n");
    return 0;
  }

  std::istringstream file(contents);

  std::string line;
  int loaded = 0;

  while (std::getline(file, line)) {

    if (line.empty() || line[0] == '#')
      continue;

    std::istringstream iss(line);

    PerfModelKey key{};
    MultiRegressionModel model{};

    size_t xtx_count = 0;
    size_t xty_count = 0;
    size_t beta_count = 0;

    iss >> std::hex >> key.model_id >> std::dec >> key.worker_id >>
        key.feature_signature >> key.feature_count >> model.n >> model.sy >>
        xtx_count;

    model.feature_count = key.feature_count;

    if (iss.fail())
      continue;

    model.xtx.resize(xtx_count);

    for (size_t i = 0; i < xtx_count; ++i) {

      iss >> model.xtx[i];
    }

    iss >> xty_count;

    if (iss.fail())
      continue;

    model.xty.resize(xty_count);

    for (size_t i = 0; i < xty_count; ++i) {

      iss >> model.xty[i];
    }

    iss >> beta_count;

    if (iss.fail())
      continue;

    model.beta.resize(beta_count);

    for (size_t i = 0; i < beta_count; ++i) {

      iss >> model.beta[i];
    }

    if (iss.fail())
      continue;

    /*
     * Basic consistency check.
     *
     * For k features:
     *
     *   dim = k + 1
     *   XTX = dim x dim
     *   XTy = dim
     *   beta = dim
     */
    size_t dim = model.feature_count + 1;

    if (model.xtx.size() != dim * dim || model.xty.size() != dim ||
        model.beta.size() != dim) {

      printf("PERF MODEL: invalid entry "
             "model=0x%lx worker=%d\n",
             static_cast<unsigned long>(key.model_id), key.worker_id);

      continue;
    }

    models[key] = std::move(model);

    loaded++;
  }

  return loaded;
}

void __kmpc_dmdas_add_current_task_perf_feature(int kind, double value) {
  int gtid = __kmp_get_gtid();

  if (gtid < 0)
    return;

  kmp_info_t *thread = __kmp_threads[gtid];

  if (!thread)
    return;

  kmp_taskdata_t *taskdata = thread->th.th_current_task;

  if (!taskdata)
    return;

  kmp_task_t *omp_task = KMP_TASKDATA_TO_TASK(taskdata);

  std::lock_guard<std::mutex> lock(dmdas_mutex);

  auto it = g_task_map.find(omp_task);

  if (it == g_task_map.end())
    return;

  DMDASTask *task = it->second;

  task->perf_features.add(static_cast<PerfFeatureKind>(kind), value);
}

void __kmpc_dmdas_add_next_task_perf_feature(int kind, double value) {
  int gtid = __kmp_get_gtid();

  if (gtid < 0)
    return;

  std::lock_guard<std::mutex> lock(dmdas_mutex);

  g_pending_perf_features[gtid].add(static_cast<PerfFeatureKind>(kind), value);
}


// Frozen performance model for the augmented legacy scheduler.
// Reuse the DMDAS model format and prediction implementation.
static PerformanceModel g_legacy_perf_model;

static bool g_legacy_perf_model_loaded = false;

struct LegacyPerfEntry {
  PerfFeatures features;
  size_t references = 1;
};

static std::unordered_map<int32_t, LegacyPerfEntry>
    g_legacy_perf_features;

bool __kmp_legacy_perf_enabled() {
  const char *value = getenv("OMPCLUSTER_HEFT_USE_PERF_MODEL");
  return value && strcmp(value, "1") == 0;
}

void __kmp_legacy_perf_capture(int32_t task_id, int gtid) {
  std::lock_guard<std::mutex> lock(dmdas_mutex);

  auto it = g_pending_perf_features.find(gtid);

  if (it == g_pending_perf_features.end())
    return;

  if (__kmp_legacy_perf_enabled()) {
    if (g_legacy_perf_features.count(task_id)) {
      fprintf(stderr,
              "HEFT PERF MODEL: duplicate task id %d\n", task_id);
      std::abort();
    }

    LegacyPerfEntry entry;
    entry.features = std::move(it->second);

    g_legacy_perf_features.emplace(task_id, std::move(entry));
  }

  g_pending_perf_features.erase(it);
}

void __kmp_legacy_perf_retain(int32_t task_id) {
  std::lock_guard<std::mutex> lock(dmdas_mutex);

  auto it = g_legacy_perf_features.find(task_id);

  if (it != g_legacy_perf_features.end())
    ++it->second.references;
}

void __kmp_legacy_perf_release(int32_t task_id) {
  std::lock_guard<std::mutex> lock(dmdas_mutex);

  auto it = g_legacy_perf_features.find(task_id);

  if (it == g_legacy_perf_features.end())
    return;

  if (--it->second.references == 0)
    g_legacy_perf_features.erase(it);
}

bool __kmp_legacy_perf_predict(int32_t task_id,
                               void *outlined_fn_id,
                               int device_id,
                               double &prediction) {
  std::lock_guard<std::mutex> lock(dmdas_mutex);

  if (!__kmp_legacy_perf_enabled())
    return false;

  if (!g_legacy_perf_model_loaded) {
    validate_strict_perf_configuration();

    std::string dir = get_perf_model_dir();

    if (dir.empty() ||
        g_legacy_perf_model.load(dir.c_str()) <= 0) {
      fprintf(stderr,
              "HEFT PERF MODEL: cannot load calibrated model\n");
      std::abort();
    }

    g_legacy_perf_model_loaded = true;
  }

  auto it = g_legacy_perf_features.find(task_id);

  if (it == g_legacy_perf_features.end())
    return false;

  return g_legacy_perf_model.predict(
      get_stable_model_id(outlined_fn_id),
      device_id,
      it->second.features,
      prediction);
}

bool __kmp_dmdas_owns_task(kmp_task_t *task) {

  std::lock_guard<std::mutex> lock(dmdas_mutex);
  return g_task_map.find(task) != g_task_map.end();
}

bool __kmp_dmdas_all_tasks_completed() {
  std::lock_guard<std::mutex> lock(dmdas_mutex);

  for (DMDASTask *task : g_dmdas_tasks) {
    if (!task->completed) {
      fprintf(
          stderr,
          "[DMDAS-STUCK] "
          "instance=%d omp_id=%d "
          "completed=%d submitted=%d native_ready=%d "
          "remaining=%d transfers=%zu pending=%d ready=%d "
          "assigned=%p\\n",
          task->instance_id, KMP_TASK_TO_TASKDATA(task->omp_task)->td_task_id,
          static_cast<int>(task->completed), static_cast<int>(task->submitted),
          static_cast<int>(task->native_ready),
          task->remaining_dependencies.load(), task->transfers.size(),
          task->pending_transfers.load(),
          static_cast<int>(task->transfers_ready.load()),
          static_cast<void *>(task->assigned_worker));
      fflush(stderr);
      return false;
    }
  }

  return true;
}

void __kmp_dmdas_prepare_replay(kmp_taskdata_t *parent_task) {
  std::lock_guard<std::mutex> lock(dmdas_mutex);

  for (DMDASTask *task : g_dmdas_tasks) {

    kmp_taskdata_t *td = KMP_TASK_TO_TASKDATA(task->omp_task);

    td->td_parent = parent_task;

    kmp_taskgroup_t *parent_taskgroup = parent_task->td_taskgroup;

    KMP_ATOMIC_INC(&parent_task->td_incomplete_child_tasks);

    if (parent_taskgroup) {
      KMP_ATOMIC_INC(&parent_taskgroup->count);
      td->td_taskgroup = parent_taskgroup;
    } else {
      td->td_taskgroup = nullptr;
    }

    if (parent_task->td_flags.tasktype == TASK_EXPLICIT) {
      KMP_ATOMIC_INC(&parent_task->td_allocated_child_tasks);
    }

    if (td->td_flags.hidden_helper) {
      td->td_flags.task_serial = FALSE;

      KMP_ATOMIC_INC(&__kmp_unexecuted_hidden_helper_tasks);
    }
  }
}

void RuntimeTransferExecutor::worker_loop() {
  while (true) {
    DMDASTask *task = nullptr;

    {
      std::unique_lock<std::mutex> lock(queue_mutex);

      queue_cv.wait(lock, [this]() { return stopping || !queue.empty(); });

      if (stopping && queue.empty())
        return;

      task = queue.front();
      queue.pop();
    }

    if (task == nullptr)
      continue;

    for (RuntimeTransfer *transfer : task->transfers) {

      while (!g_transfer_manager.completed(transfer)) {
        g_transfer_manager.progress(transfer);

        if (!g_transfer_manager.completed(transfer))
          std::this_thread::yield();
      }

      task->pending_transfers.fetch_sub(1, std::memory_order_relaxed);
    }

    task->transfers_ready.store(true, std::memory_order_release);

    scheduler_pending.store(true, std::memory_order_release);

    /*
     * A transfer completion may make a compute task runnable while
     * no scheduler invocation is active. The scheduler itself already
     * serializes concurrent invocations through scheduler_running.
     */
    __kmp_dmdas_run_ready_tasks();
  }
}

void RuntimeExecutor::execute(RuntimeWorker *worker, DMDASTask *task) {

  /*
   * Compute execution must only receive tasks whose data transfers
   * have already completed in RuntimeTransferExecutor.
   */
  KMP_ASSERT(task->transfers_ready.load(std::memory_order_acquire));

  kmp_taskdata_t *taskdata = KMP_TASK_TO_TASKDATA(task->omp_task);

  // const int device = worker->device_id;

  /*__kmpc_setTaskStateWithDevice(
      taskdata->td_task_id,
      device,
      TaskState::SCHEDULED);*/

  task->submit_time = std::chrono::high_resolution_clock::now();

  task->submitted_to_openmp = true;

  const bool hidden_helper = taskdata->td_flags.hidden_helper;

  kmp_int32 ret = __kmp_omp_task(task->gtid, task->omp_task, false);

  if (hidden_helper) {

    __kmp_hidden_helper_worker_thread_signal();
  }
}

RuntimeTransfer *RuntimeTransferManager::find(RuntimeData *data,
                                              RuntimeNode *src,
                                              RuntimeNode *dst) {

  TransferKey key{data, src, dst};

  auto it = active_transfers.find(key);

  if (it == active_transfers.end())
    return nullptr;

  RuntimeTransfer *transfer = it->second;

  if (transfer->state.load(std::memory_order_acquire) ==
      RuntimeTransfer::TRANSFER_FINISHED) {
    return nullptr;
  }

  return transfer;
}

void RuntimeTransferManager::clear_finished() {
  std::lock_guard<std::mutex> lock(transfers_mutex);

  auto it = transfers.begin();

  while (it != transfers.end()) {

    RuntimeTransfer *transfer = *it;

    if (transfer->state.load(std::memory_order_acquire) ==
        RuntimeTransfer::TRANSFER_FINISHED) {

      TransferKey key{transfer->data, transfer->src, transfer->dst};

      auto active_it = active_transfers.find(key);

      if (active_it != active_transfers.end() &&
          active_it->second == transfer) {
        active_transfers.erase(active_it);
      }

      delete transfer;
      it = transfers.erase(it);

    } else {
      ++it;
    }
  }
}

RuntimeTransfer *RuntimeTransferManager::submit(RuntimeData *data,
                                                RuntimeNode *src,
                                                RuntimeNode *dst) {

  std::lock_guard<std::mutex> lock(transfers_mutex);

  RuntimeTransfer *existing = find(data, src, dst);

  if (existing != nullptr) {
    if (existing->generation != data->generation ||
        existing->bytes != data->size) {
      fprintf(stderr,
              "[DMDAS-COHERENCE] incompatible active transfer\n");
      std::abort();
    }
    return existing;
  }

  RuntimeTransfer *t = new RuntimeTransfer{};

  t->data = data;
  t->addr = data->addr;
  t->bytes = data->size;
  t->generation = data->generation;
  t->src = src;
  t->dst = dst;

  t->completion_time =
      src ? transfer_time(src, dst, data->size) : 0.0;

  t->finished.store(false, std::memory_order_relaxed);

  t->dma_worker = nullptr;
  t->submitted = true;
  t->started = false;

  t->state.store(RuntimeTransfer::TRANSFER_PENDING, std::memory_order_relaxed);

  transfers.push_back(t);

  TransferKey key{data, src, dst};

  active_transfers[key] = t;

  return t;
}

static void execute_ompc_transfer(void *addr, RuntimeNode *src,
                                  RuntimeNode *dst, size_t bytes) {
  if (addr == nullptr || dst == nullptr)
    return;

  if (src == nullptr) {
    using AllocateFn = void (*)(void *, int64_t, int64_t);

    auto allocate = reinterpret_cast<AllocateFn>(
        KMP_DLSYM("__tgt_target_dmdas_allocate"));

    if (!allocate) {
      fprintf(stderr, "[DMDAS-ALLOC] missing allocation API\n");
      std::abort();
    }

    allocate(addr, static_cast<int64_t>(bytes),
             static_cast<int64_t>(dst->id));
    return;
  }

  if (src == dst)
    return;

  using target_memtask_fn_t = void (*)(void *, int64_t, int64_t, int64_t);

  target_memtask_fn_t target_memtask = nullptr;

  *(void **)(&target_memtask) = KMP_DLSYM("__tgt_target_dmdas_memtask");

  KMP_ASSERT(target_memtask != nullptr);

  target_memtask(addr, static_cast<int64_t>(bytes),
                 static_cast<int64_t>(dst->id), static_cast<int64_t>(src->id));
}

void RuntimeTransferManager::progress(RuntimeTransfer *transfer) {
  if (transfer == nullptr)
    return;

  RuntimeTransfer::RuntimeTransferState expected =
      RuntimeTransfer::TRANSFER_PENDING;

  /*
   * Only one task can transition the transfer from PENDING to RUNNING.
   * Other tasks observe that the transfer is already in progress.
   */
  if (!transfer->state.compare_exchange_strong(
          expected, RuntimeTransfer::TRANSFER_RUNNING)) {
    return;
  }

  /*
   * Do not hold dmdas_mutex while performing the MPI transfer.
   */
  execute_ompc_transfer(transfer->addr, transfer->src,
                        transfer->dst, transfer->bytes);

  /*
   * RuntimeData::copies is also accessed by callbacks and the scheduler,
   * so modifications must be protected by dmdas_mutex.
   */
  {
    std::lock_guard<std::mutex> lock(dmdas_mutex);

    if (transfer->generation != transfer->data->generation ||
        transfer->bytes != transfer->data->size) {
      fprintf(stderr,
              "[DMDAS-COHERENCE] obsolete transfer addr=%p\n",
              transfer->data->addr);
      std::abort();
    }

    if (transfer->src != nullptr) {
      bool found = false;

      for (RuntimeCopy &copy : transfer->data->copies) {
        if (copy.node == transfer->dst) {
          copy.state = RuntimeCopy::VALID;
          copy.generation = transfer->generation;
          found = true;
          break;
        }
      }

      if (!found) {
        RuntimeCopy copy;
        copy.node = transfer->dst;
        copy.state = RuntimeCopy::VALID;
        copy.generation = transfer->generation;

        transfer->data->copies.push_back(copy);
      }
    }

  }

  transfer->finished.store(true, std::memory_order_release);

  transfer->state.store(RuntimeTransfer::TRANSFER_FINISHED,
                        std::memory_order_release);
}

bool RuntimeTransferManager::completed(RuntimeTransfer *transfer) {
  if (transfer == nullptr)
    return true;

  return transfer->state.load(std::memory_order_acquire) ==
         RuntimeTransfer::TRANSFER_FINISHED;
}

RuntimeData &RuntimeDataManager::get(void *addr, size_t size) {
  auto result = data_map.try_emplace(addr);
  auto &data = result.first->second;
  if (result.second) {
    data.addr = addr;
    data.size = 0;
  }

  if (size > data.size) {
    data.allocation_only = false;
    data.size = size;
  }

  return data;
}
static bool runtime_mapping_exists(
    void *addr, size_t size, RuntimeNode *node);

// Read-only locality hint for speculative prefetch.
// Actual mapping validity is checked during transfer preparation.
bool RuntimeDataManager::has_remote_input(
    void *addr, size_t bytes, RuntimeNode *dst) const {

  if (!addr || !bytes || !dst)
    return false;

  auto it = data_map.find(addr);

  if (it == data_map.end() || it->second.size < bytes)
    return false;

  const RuntimeData &data = it->second;

  bool remote = false;

  for (const auto &copy : data.copies) {
    if (!copy.node ||
        copy.state != RuntimeCopy::VALID ||
        copy.generation != data.generation)
      continue;

    if (copy.node == dst)
      return false;

    remote = true;
  }

  return remote;
}

bool RuntimeDataManager::has_known_valid_copy(
    void *addr, size_t bytes) const {
  auto it = data_map.find(addr);

  if (it == data_map.end() || it->second.size < bytes)
    return false;

  for (const auto &copy : it->second.copies)
    if (copy.state == RuntimeCopy::VALID &&
        copy.generation == it->second.generation &&
        runtime_mapping_exists(
            addr, bytes, copy.node))
      return true;

  return false;
}

bool RuntimeDataManager::has_valid_copy(RuntimeData &data, RuntimeNode *node) {
  for (auto &copy : data.copies) {
    if (copy.node == node &&
        copy.state == RuntimeCopy::VALID &&
        copy.generation == data.generation) {
      if (runtime_mapping_exists(
              data.addr, data.size, node))
        return true;

      copy.state = RuntimeCopy::INVALID;
    }
  }

  return false;
}


static bool runtime_mapping_exists(
    void *addr, size_t size, RuntimeNode *node) {

  using query_fn_t = int (*)(void *, int64_t, int64_t);

  query_fn_t query = nullptr;

  *(void **)(&query) =
      KMP_DLSYM("__tgt_target_mapping_exists");

  if (!query) {
    fprintf(stderr,
            "DMDAS: mapping query API unavailable\n");
    std::abort();
  }

  return node && addr && size &&
         query(addr, static_cast<int64_t>(size),
               static_cast<int64_t>(node->id)) != 0;
}


void RuntimeDataManager::write(
    RuntimeData &data, RuntimeNode *node) {
  data.allocation_only = false;

  ++data.generation;
  RuntimeCopy *existing = nullptr;

  for (auto &copy : data.copies) {
    if (copy.node == node)
      existing = &copy;

    copy.state = RuntimeCopy::INVALID;
  }

  if (!runtime_mapping_exists(data.addr, data.size, node)) {
    if (getenv("OMPCLUSTER_DMDAS_PLACEMENT_DEBUG"))
      fprintf(stderr,
              "[DMDAS-RESIDENCY] no live mapping "
              "addr=%p bytes=%zu device=%d\n",
              data.addr, data.size, (int)node->id);

    return;
  }

  if (existing) {
    existing->state = RuntimeCopy::VALID;
    existing->generation = data.generation;
  } else {
    RuntimeCopy copy;
    copy.node = node;
    copy.state = RuntimeCopy::VALID;
    copy.generation = data.generation;
    data.copies.push_back(copy);
  }
}

void RuntimeDataManager::read(RuntimeData &data, RuntimeNode *node) {
  if (!has_valid_copy(data, node)) {
    RuntimeNode *src = source(data, node);

    if (src) {
      g_transfer_manager.submit(&data, src, node);
    }
  }
}

RuntimeNode *RuntimeDataManager::source(RuntimeData &data,
                                        RuntimeNode *dst) {
  RuntimeNode *best_src = nullptr;
  double best_cost = DBL_MAX;

  for (auto &copy : data.copies) {
    if (copy.state != RuntimeCopy::VALID ||
        copy.generation != data.generation)
      continue;

    if (!runtime_mapping_exists(
            data.addr, data.size, copy.node)) {
      copy.state = RuntimeCopy::INVALID;
      continue;
    }

    // Prefer an existing valid copy on the destination.
    if (copy.node == dst)
      return dst;

    double cost = transfer_time(copy.node, dst, data.size);

    if (best_src == nullptr || cost < best_cost) {
      best_src = copy.node;
      best_cost = cost;
    }
  }

  return best_src;
}

void RuntimeScheduler::insert_sorted(RuntimeWorker *worker, DMDASTask *task) {
  auto it = worker->ready_queue.begin();

  while (it != worker->ready_queue.end() && (*it)->priority <= task->priority) {
    ++it;
  }

  worker->ready_queue.insert(it, task);
}

double RuntimeScheduler::compute_bottom_level(
    DMDASTask *task, std::unordered_map<DMDASTask *, bool> &visited) {
  if (visited[task])
    return task->bottom_level;

  visited[task] = true;

  double best = 0.0;

  for (DMDASTask *succ : task->successors) {
    best = std::max(best, compute_bottom_level(succ, visited));
  }

  double average_compute_cost = 0.0;

  for (RuntimeWorker &worker : g_workers) {
    average_compute_cost += g_perf_model.compute_cost(task, &worker);
  }

  if (!g_workers.empty()) {
    average_compute_cost /= static_cast<double>(g_workers.size());
  }

  task->bottom_level = average_compute_cost + best;

  return task->bottom_level;
}

void RuntimeScheduler::update_priorities() {
  std::unordered_map<DMDASTask *, bool> visited;

  for (DMDASTask *task : g_dmdas_tasks)
    visited[task] = false;

  for (DMDASTask *task : g_dmdas_tasks)
    compute_bottom_level(task, visited);
}

void RuntimeScheduler::recompute_priorities() { update_priorities(); }


// Optional initial host-to-device communication model.
// Latency is expressed in seconds, bandwidth in bytes/second.
static double host_model_parameter(const char *key, int device,
                                   double fallback, bool positive) {
  char name[128];
  snprintf(name, sizeof(name), "%s_%d", key, device);

  const char *value = getenv(name);
  if (!value)
    value = getenv(key);

  if (!value)
    return fallback;

  char *end = nullptr;
  double result = std::strtod(value, &end);

  if (end == value || *end != '\0' ||
      !std::isfinite(result) || result < 0.0 ||
      (positive && result == 0.0)) {
    fprintf(stderr, "DMDAS: invalid host model parameter %s=%s\n",
            key, value);
    std::abort();
  }

  return result;
}

static double host_transfer_cost(DMDASTask *task,
                                 RuntimeWorker *worker) {
  // Disabled by default to preserve historical scheduling.
  double bandwidth = host_model_parameter(
      "OMPCLUSTER_DMDAS_HOST_BANDWIDTH", worker->device_id,
      0.0, true);

  if (bandwidth == 0.0 || task->model_id == 0)
    return 0.0;

  double latency = host_model_parameter(
      "OMPCLUSTER_DMDAS_HOST_LATENCY", worker->device_id,
      0.0, false);

  if (task->mappings.empty())
    return 0.0;

  // Mapping ABI flags from offload/include/omptarget.h.
  constexpr uint64_t MapTo = 0x001;
  constexpr uint64_t MapAlways = 0x004;
  constexpr uint64_t MapPrivate = 0x080;
  constexpr uint64_t MapLiteral = 0x100;

  std::unordered_map<void *, size_t> counted;
  double cost = 0.0;

  for (const auto &mapping : task->mappings) {
    uint64_t type = mapping.type;

    if (!(type & MapTo) || (type & (MapPrivate | MapLiteral)))
      continue;

    if (mapping.bytes <= 0 || !mapping.addr)
      continue;

    void *addr = mapping.addr;
    size_t bytes = static_cast<size_t>(mapping.bytes);

    bool covered_by_dependency = false;

    for (size_t D = 0; D < task->deps.size(); ++D) {
      const auto &dep = task->deps[D];

      if (dep.flags.in &&
          reinterpret_cast<void *>(dep.base_addr) == addr &&
          task->dep_sizes[D] >= bytes) {
        covered_by_dependency = true;
        break;
      }
    }

    // Only exclude ordinary mappings covered by the dependency
    // transfer model. This query must not mutate data_map.
    if (!(type & MapAlways) &&
        covered_by_dependency &&
        g_data_manager.has_known_valid_copy(addr, bytes))
      continue;

    // Avoid counting identical mapped regions twice.
    auto it = counted.find(addr);

    if (it == counted.end()) {
      counted.emplace(addr, bytes);
      cost += latency + static_cast<double>(bytes) / bandwidth;
    } else if (bytes > it->second) {
      cost += static_cast<double>(bytes - it->second) / bandwidth;
      it->second = bytes;
    }
  }

  return cost;
}


// Experimental ownership tracking for simple explicit mappings.
// Protected by dmdas_mutex.
struct DMDASMappingOwner {
  RuntimeWorker *worker;
  size_t bytes;
  unsigned refs;
};

static std::unordered_map<void *, DMDASMappingOwner>
    g_dmdas_mapping_owners;

// Protected by dmdas_mutex.
static bool g_dmdas_replaying = false;

static bool simple_mapping_operation(DMDASTask *task) {
  if (task->mappings.size() != 1)
    return false;

  const auto &m = task->mappings.front();

  if (!m.addr || m.bytes <= 0)
    return false;

  if (task->operation == TargetOperation::DataBegin)
    return m.type == 0 || m.type == 1;

  if (task->operation == TargetOperation::DataEnd)
    return m.type == 0;

  return false;
}

static RuntimeWorker *mapping_owner(DMDASTask *task) {
  if (!simple_mapping_operation(task))
    return nullptr;

  const auto &m = task->mappings.front();
  auto it = g_dmdas_mapping_owners.find(m.addr);

  if (it == g_dmdas_mapping_owners.end() ||
      it->second.bytes != static_cast<size_t>(m.bytes))
    return nullptr;

  return it->second.worker;
}

static std::unordered_set<DMDASTask *>
    g_dmdas_cleanup_in_progress;

static void complete_mapping_operation(
    DMDASTask *task, RuntimeWorker *worker) {

  if (!simple_mapping_operation(task))
    return;

  const auto &m = task->mappings.front();

  if (task->operation == TargetOperation::DataBegin) {
    auto result = g_dmdas_mapping_owners.emplace(
        m.addr, DMDASMappingOwner{
            worker, static_cast<size_t>(m.bytes), 0});

    auto &owner = result.first->second;

    if (owner.worker != worker ||
        owner.bytes != static_cast<size_t>(m.bytes)) {
      g_dmdas_mapping_owners.erase(result.first);
      return;
    }

    ++owner.refs;

  } else {
    auto it = g_dmdas_mapping_owners.find(m.addr);

    if (it == g_dmdas_mapping_owners.end() ||
        it->second.worker != worker ||
        it->second.bytes != static_cast<size_t>(m.bytes))
      return;

    if (--it->second.refs == 0)
      g_dmdas_mapping_owners.erase(it);
  }
}

void RuntimeScheduler::submit(DMDASTask *task) {
  // Locality coefficient in seconds per byte.
  // Preserve the historical policy unless explicitly configured.
  static const double locality_coef = []() -> double {
    const char *value = getenv("OMPCLUSTER_DMDAS_LOCALITY_COEF");
    if (!value)
      return 0.0;

    char *end = nullptr;
    double coef = std::strtod(value, &end);

    if (end == value || *end != '\0' ||
        !std::isfinite(coef) || coef < 0.0) {
      fprintf(stderr,
              "DMDAS: invalid OMPCLUSTER_DMDAS_LOCALITY_COEF=%s\n",
              value);
      std::abort();
    }

    return coef;
  }();

  // update_priorities();

  RuntimeWorker *best_worker = nullptr;

  double best_score = DBL_MAX;
  double best_cost = 0.0;
  double best_compute_cost = 0.0;

  if (getenv("OMPCLUSTER_DMDAS_PLACEMENT_DEBUG")) {
    fprintf(stderr,
            "[DMDAS-OP] task=%d op=%d args=%zu\n",
            task->instance_id,
            static_cast<int>(task->operation),
            task->mappings.size());

    for (size_t i = 0; i < task->mappings.size(); ++i) {
      const auto &mapping = task->mappings[i];

      fprintf(stderr,
              "[DMDAS-MAP] task=%d arg=%zu addr=%p "
              "bytes=%lld type=0x%llx\n",
              task->instance_id, i, mapping.addr,
              static_cast<long long>(mapping.bytes),
              static_cast<unsigned long long>(mapping.type));
    }
  }

  // Register input regions once before evaluating candidates.
  for (size_t I = 0; I < task->deps.size(); ++I) {
    const auto &dep = task->deps[I];

    if (dep.flags.in)
      g_data_manager.get(
          reinterpret_cast<void *>(dep.base_addr),
          task->dep_sizes[I]);
  }

  RuntimeWorker *producer_worker = nullptr;

  if (task->is_target_data_task &&
      task->successors.empty() &&
      !task->predecessors.empty()) {

    bool unambiguous = true;

    for (DMDASTask *pred : task->predecessors) {
      if (!pred || !pred->completed ||
          pred->model_id == 0 ||
          !pred->assigned_worker) {
        unambiguous = false;
        break;
      }

      if (!producer_worker)
        producer_worker = pred->assigned_worker;
      else if (producer_worker != pred->assigned_worker) {
        unambiguous = false;
        break;
      }
    }

    if (!unambiguous)
      producer_worker = nullptr;
  }

  if (producer_worker &&
      getenv("OMPCLUSTER_DMDAS_PLACEMENT_DEBUG")) {
    fprintf(stderr,
            "[DMDAS-TERMINAL] task=%d follows device=%d\n",
            task->instance_id,
            producer_worker->device_id);
  }

  RuntimeWorker *owner_worker = mapping_owner(task);

  if (owner_worker)
    producer_worker = owner_worker;

  // Replay exposes the entire successor graph at once.
  // Until allocation scoring accounts for memory capacity,
  // avoid concentrating root allocations on the fastest GPU.
  const bool allocation_lookahead =
      !g_dmdas_replaying &&
      !owner_worker && !producer_worker &&
      task->operation == TargetOperation::DataBegin &&
      task->mappings.size() == 1 &&
      task->mappings.front().addr != nullptr &&
      task->mappings.front().bytes > 0 &&
      task->mappings.front().type == 0;

  std::vector<DMDASTask *> allocation_consumers;

  if (allocation_lookahead) {
    for (auto *succ : task->successors) {
      if (succ && !succ->completed &&
          succ->operation == TargetOperation::Compute &&
          succ->model_id != 0)
        allocation_consumers.push_back(succ);
    }
  }

  for (auto &worker : g_workers) {

    if (producer_worker && &worker != producer_worker)
      continue;

    double compute_cost = g_perf_model.compute_cost(task, &worker);

    double initial_transfer = host_transfer_cost(task, &worker);
    double transfer_cost = initial_transfer;

    double cost = 0.0;

    double locality_bonus = 0.0;

    for (size_t i = 0; i < task->deps.size(); ++i) {
      auto &dep = task->deps[i];

      if (!dep.flags.in)
        continue;

      void *addr = reinterpret_cast<void *>(dep.base_addr);

      size_t size = task->dep_sizes[i];

      RuntimeData &data = g_data_manager.get(addr, size);

      /*double transfer =
          g_data_manager.transfer_cost(
              data,
              worker.node);
       */

      RuntimeNode *src = g_data_manager.source(data, worker.node);

      /*
       * If no proxy owns a copy, the data is still on the host.
       * Let libomptarget perform the initial host-to-device mapping.
       */
      if (src != nullptr) {

        double transfer = g_data_manager.transfer_cost(data, worker.node);

        transfer_cost += transfer;

        if (g_data_manager.has_valid_copy(data, worker.node)) {
          locality_bonus += data.size;
        }
      }
    }

    cost = std::max(worker.available_time,
                    transfer_cost - initial_transfer)
           + compute_cost + initial_transfer;

    double score = cost - task->bottom_level -
                   locality_bonus * locality_coef;

    if (!allocation_consumers.empty()) {
      double consumer_cost = 0.0;

      for (auto *consumer : allocation_consumers)
        consumer_cost += g_perf_model.compute_cost(consumer, &worker);

      score += consumer_cost / allocation_consumers.size();
    }


    if (getenv("OMPCLUSTER_DMDAS_PLACEMENT_DEBUG")) {
      fprintf(stderr,
              "[DMDAS-PLACEMENT] task=%d model=%zx features=%zu "
              "worker=%d device=%d type=%d "
              "available=%.9g compute=%.9g transfer=%.9g "
              "host_transfer=%.9g "
              "locality_bytes=%.0f bottom=%.9g score=%.9g\n",
              task->instance_id, task->model_id,
              task->perf_features.values.size(), worker.id, worker.device_id,
              worker.device_type, worker.available_time, compute_cost,
              transfer_cost, initial_transfer, locality_bonus,
              task->bottom_level, score);
    }

    if (score < best_score) {
      best_score = score;
      best_cost = cost;
      best_compute_cost = compute_cost + initial_transfer;
      best_worker = &worker;
    }
  }

  /*
   * Calibration-only worker override.
   *
   * This is intentionally applied after normal DMDAS scoring so the
   * production scheduling policy remains unchanged unless the explicit
   * environment variable is set.
   *
   * GPU1 mapping:
   *   worker 0 = CPU
   *   worker 1 = CUDA / P100
   */
  if (const char *force_env = getenv("OMPCLUSTER_DMDAS_FORCE_WORKER")) {

    int forced_worker = atoi(force_env);

    if (!owner_worker && forced_worker >= 0 &&
        static_cast<size_t>(forced_worker) < g_workers.size()) {

      best_worker = &g_workers[forced_worker];

      /*
       * Recompute the selected worker's predicted availability.
       * This value is only bookkeeping during calibration; the
       * measured execution time remains the value recorded by the
       * performance model callback.
       */
      best_compute_cost =
          g_perf_model.compute_cost(task, best_worker)
          + host_transfer_cost(task, best_worker);
      best_cost = best_worker->available_time
                  + best_compute_cost;
      best_score = best_cost - task->bottom_level;

      if (getenv("OMPCLUSTER_DMDAS_PLACEMENT_DEBUG")) {
        fprintf(stderr,
                "[DMDAS-FORCE-WORKER] task=%d model=%zx "
                "worker=%d device=%d type=%d\\n",
                task->instance_id, task->model_id, best_worker->id,
                best_worker->device_id, best_worker->device_type);
      }
    }
  }

  if (getenv("OMPCLUSTER_DMDAS_PLACEMENT_DEBUG") && best_worker != nullptr) {
    fprintf(stderr,
            "[DMDAS-SELECT] task=%d model=%zx features=%zu "
            "worker=%d device=%d type=%d "
            "cost=%.9g score=%.9g\n",
            task->instance_id, task->model_id,
            task->perf_features.values.size(), best_worker->id,
            best_worker->device_id, best_worker->device_type, best_cost,
            best_score);
  }

  if (!best_worker) {
    fprintf(stderr, "DMDAS: no valid worker for task %d\n",
            task->instance_id);
    std::abort();
  }

  task->pending_transfers.store(
      0, std::memory_order_relaxed);
  task->transfers_started.store(
      false, std::memory_order_relaxed);
  task->transfers_ready.store(
      false, std::memory_order_relaxed);

  if (best_worker == nullptr) {
    printf("DMDAS ERROR: no worker selected for task %d\n", task->instance_id);
    return;
  }

  task->reserved_load =
      std::max(0.0, best_compute_cost);

  best_worker->available_time += task->reserved_load;

  task->priority = best_score;

  if (task->model_id != 0 && best_worker != nullptr) {
    if (best_worker->id >= 0 &&
        static_cast<size_t>(best_worker->id) < g_compute_placement.size()) {

      g_compute_placement[best_worker->id]++;
    }
  }

  // insert_sorted(best_worker, task);
  best_worker->ready_queue.push_back(task);

  task->submitted = true;
}

void RuntimeScheduler::prepare_transfers(
    RuntimeWorker *worker, DMDASTask *task) {

  KMP_ASSERT(!task->transfers_started.load(
      std::memory_order_relaxed));

  if (task->model_id != 0 && task->transfers.empty()) {
    for (size_t i = 0; i < task->deps.size(); ++i) {
      auto &dep = task->deps[i];
      if (!dep.flags.in)
        continue;

      void *addr = reinterpret_cast<void *>(dep.base_addr);

      size_t size = task->dep_sizes[i];

      RuntimeData &data = g_data_manager.get(addr, size);

      /*
       * No transfer is required if the destination node
       * already owns a valid copy.
       */
      if (g_data_manager.has_valid_copy(data, worker->node)) {
        continue;
      }

      RuntimeNode *src = g_data_manager.source(data, worker->node);

      if (src == nullptr && data.allocation_only) {
        if (!runtime_mapping_exists(
                data.addr, data.size, worker->node)) {
          RuntimeTransfer *allocation =
              g_transfer_manager.submit(
                  &data, nullptr, worker->node);
          task->transfers.push_back(allocation);
        }
        continue;
      }


      if (src != nullptr) {

        RuntimeTransfer *transfer =
            g_transfer_manager.submit(&data, src, worker->node);

        task->transfers.push_back(transfer);
      }
    }
  }

  /*
   * Async-transfer bookkeeping.
   *
   * For now this does not alter scheduling behavior. A task with no
   * required transfer is immediately data-ready. Otherwise its transfer
   * engine state starts as not-yet-started.
   */
  const bool has_transfers = !task->transfers.empty();

  task->pending_transfers.store(static_cast<int>(task->transfers.size()),
                                std::memory_order_relaxed);

  task->transfers_started.store(true, std::memory_order_relaxed);

  task->transfers_ready.store(!has_transfers, std::memory_order_release);

  /*
   * Start data movement independently from compute scheduling.
   * The compute worker is NOT marked busy here.
   */
  if (has_transfers) {
    g_transfer_executor.submit(task);
  }

}

// Prefer dependency-ready release operations over
// additional work that may increase memory residency.
static bool dmdas_dispatch_precedes(
    const DMDASTask *candidate,
    const DMDASTask *current) {

  const bool candidate_release =
      candidate->operation == TargetOperation::DataEnd;

  const bool current_release =
      current->operation == TargetOperation::DataEnd;

  if (candidate_release != current_release)
    return candidate_release;

  return candidate->bottom_level > current->bottom_level;
}

// Prefetch only compute tasks requiring actual data movement.
// Allocation-only operations remain on the execution path.
static bool dmdas_prefetch_candidate(
    RuntimeWorker *worker, DMDASTask *task) {

  if (task->operation != TargetOperation::Compute ||
      task->model_id == 0)
    return false;

  for (size_t i = 0; i < task->deps.size(); ++i) {
    const auto &dep = task->deps[i];

    if (!dep.flags.in)
      continue;

    void *addr = reinterpret_cast<void *>(dep.base_addr);
    size_t size = task->dep_sizes[i];

    if (g_data_manager.has_remote_input(
            addr, size, worker->node))
      return true;
  }

  return false;
}

DMDASTask *RuntimeScheduler::pick_next(RuntimeWorker *worker) {
  const bool compute_slot =
      worker->active_tasks.size() < worker->capacity;

  auto &queue = worker->ready_queue;

  if (queue.empty())
    return nullptr;

  // Finish already admitted tasks before preparing more.
  size_t preparing = 0;
  auto ready = queue.end();

  for (auto it = queue.begin(); it != queue.end(); ++it) {
    DMDASTask *task = *it;

    if (!task->transfers_started.load(
            std::memory_order_relaxed))
      continue;

    ++preparing;

    if (!task->transfers_ready.load(
            std::memory_order_acquire))
      continue;

    if (ready == queue.end() ||
        dmdas_dispatch_precedes(task, *ready))
      ready = it;
  }

  if (compute_slot && ready != queue.end()) {
    DMDASTask *task = *ready;
    queue.erase(ready);
    return task;
  }

  // Bound prefetched work independently of execution.
  if (preparing >= worker->capacity)
    return nullptr;

  auto best = queue.end();

  for (auto it = queue.begin(); it != queue.end(); ++it) {
    DMDASTask *task = *it;

    if (task->transfers_started.load(
            std::memory_order_relaxed))
      continue;

    if (!compute_slot &&
        !dmdas_prefetch_candidate(worker, task))
      continue;

    if (best == queue.end() ||
        dmdas_dispatch_precedes(task, *best))
      best = it;
  }

  if (best == queue.end())
    return nullptr;

  DMDASTask *task = *best;

  prepare_transfers(worker, task);

  // Tasks requiring no transfer can execute immediately.
  if (compute_slot &&
      task->transfers_ready.load(
          std::memory_order_acquire)) {
    queue.erase(best);
    return task;
  }

  // Transfer completion will wake the scheduler.
  return nullptr;
}


static void build_default_perf_features(DMDASTask *task) {
  if (!task)
    return;

  // Explicit application features have priority.
  if (!task->perf_features.empty())
    return;

  double data_bytes = 0.0;

  for (size_t i = 0; i < task->dep_sizes.size(); ++i) {
    data_bytes += static_cast<double>(task->dep_sizes[i]);
  }

  task->perf_features.add(PerfFeatureKind::DATA_BYTES, data_bytes);
}


// Shared prediction path, independent of scheduler task structures.
bool PerformanceModel::predict(uintptr_t model_id, int worker_id,
                               const PerfFeatures &features,
                               double &prediction) {
  if (model_id == 0 || features.empty())
    return false;

  PerfModelKey key{
      model_id,
      worker_id,
      get_feature_signature(features),
      features.values.size()
  };

  auto it = models.find(key);

  if (it == models.end())
    return false;

  if (perf_model_strict_enabled())
    return it->second.predict_strict(
        get_feature_values(features), prediction);

  prediction = it->second.predict(get_feature_values(features));

  return std::isfinite(prediction) && prediction >= 0.0;
}

double PerformanceModel::compute_cost(DMDASTask *task, RuntimeWorker *worker) {

  /*
   * model_id == 0 means that this task has no identifiable target
   * kernel (no td_target_info / outlined_fn_id).
   *
   * Do not inject an arbitrary 10-second compute cost into the
   * worker availability timeline.  Keep an environment override
   * for controlled ablation/reproduction of the legacy behaviour.
   */
  if (task->model_id == 0) {
    return 0.0;
  }

  build_default_perf_features(task);

  const bool strict = perf_model_strict_enabled();

  if (task->perf_features.empty()) {
    if (strict) {
      fprintf(stderr,
              "DMDAS PERF MODEL STRICT: missing features "
              "model=0x%lx worker=%d\n",
              static_cast<unsigned long>(task->model_id),
              worker->id);
      std::abort();
    }

    return 10.0;
  }

  double prediction = 0.0;

  if (!predict(task->model_id, worker->id,
               task->perf_features, prediction)) {
    if (strict) {
      fprintf(stderr,
              "DMDAS PERF MODEL STRICT: missing or invalid prediction "
              "model=0x%lx worker=%d signature=%zu features=%zu\n",
              static_cast<unsigned long>(task->model_id),
              worker->id,
              get_feature_signature(task->perf_features),
              task->perf_features.values.size());
      std::abort();
    }

    return 0.004;
  }

  PerfModelKey key{task->model_id, worker->id,
                   get_feature_signature(task->perf_features),
                   task->perf_features.values.size()};

  auto it = execution_feedback.find(key);
  if (it != execution_feedback.end()) {
    const auto values = get_feature_values(task->perf_features);
    for (const auto &feedback : it->second) {
      if (feedback.features == values && feedback.samples != 0) {
        const double corrected =
            prediction * std::max(1.0, feedback.mean_ratio);
        if (std::isfinite(corrected))
          return corrected;
        break;
      }
    }
  }

  return prediction;
}

double PerformanceModel::transfer_cost(RuntimeData *data,
                                       RuntimeWorker *worker) {
  return g_data_manager.transfer_cost(*data, worker->node);
}

void PerformanceModel::record_execution(DMDASTask *task, RuntimeWorker *worker,
                                        double duration) {

  build_default_perf_features(task);

  if (task->perf_features.empty())
    return;

  std::vector<double> features = get_feature_values(task->perf_features);

  size_t feature_signature = get_feature_signature(task->perf_features);

  PerfModelKey key{task->model_id, worker->id, feature_signature,
                   task->perf_features.values.size()};

  // Correct underestimated execution costs without modifying
  // the calibrated regression or its strict validation semantics.
  // CPU-only feedback ablation.
  // DeviceType ABI: Shared/APITypes.h.
  constexpr int CPU_DEVICE_TYPE = 1;

  if (worker->device_type == CPU_DEVICE_TYPE &&
      task->model_id != 0 &&
      std::isfinite(duration) && duration > 0.0 &&
      (perf_model_strict_enabled() ||
       g_perf_model_frozen.load(std::memory_order_relaxed))) {

    double baseline = 0.0;

    if (predict(task->model_id, worker->id,
                task->perf_features, baseline) &&
        std::isfinite(baseline) && baseline > 0.0) {

      const double ratio = duration / baseline;

      if (std::isfinite(ratio) && ratio > 0.0) {
        auto &entries = execution_feedback[key];

        ExecutionFeedback *feedback = nullptr;

        for (auto &entry : entries) {
          if (entry.features == features) {
            feedback = &entry;
            break;
          }
        }

        if (!feedback) {
          entries.emplace_back();
          feedback = &entries.back();
          feedback->features = features;
        }

        ++feedback->samples;

        feedback->mean_ratio +=
            (ratio - feedback->mean_ratio) /
            static_cast<double>(feedback->samples);
      }
    }
  }

  // Preserve the existing optional regression training path.
  if (!perf_model_strict_enabled() &&
      !g_perf_model_frozen.load(std::memory_order_relaxed)) {

    models[key].update(features, duration);
  }

  if (perf_samples_enabled()) {
    std::string dir = get_perf_model_dir();
    if (!dir.empty())
      save_sample(dir.c_str(), task, worker, duration);
  }
}

static double transfer_time(RuntimeNode *src,
                            RuntimeNode *dst, size_t bytes) {
  if (src == dst)
    return 0.0;

  if (dst->id < 0 ||
      static_cast<size_t>(dst->id) >= src->communication.size()) {
    fprintf(stderr,
            "DMDAS: invalid destination device %d\n",
            dst->id);
    std::abort();
  }

  return src->communication[dst->id].seconds(bytes);
}

double RuntimeDataManager::transfer_cost(RuntimeData &data, RuntimeNode *node) {
  RuntimeNode *src = source(data, node);

  if (src == nullptr)
    return DBL_MAX;

  return transfer_time(src, node, data.size);
}

void RuntimeScheduler::task_completed(DMDASTask *task) {
  if (task->completed)
    return;

  task->completed = true;

  for (DMDASTask *succ : task->successors) {
    int remaining = succ->remaining_dependencies.fetch_sub(1) - 1;

    if (remaining == 0 && succ->native_ready)
      submit(succ);
  }
}

void __kmp_dmdas_native_ready(kmp_task_t *omp_task) {
  std::lock_guard<std::mutex> lock(dmdas_mutex);

  auto it = g_task_map.find(omp_task);

  if (it == g_task_map.end())
    return;

  DMDASTask *task = it->second;

  task->native_ready = true;

  if (task->remaining_dependencies.load() == 0 && !task->submitted) {
    g_scheduler.submit(task);
    scheduler_pending.store(true);
  }
}

void __kmp_dmdas_init(int /*nworkers*/) {
  int ndevices = omp_get_num_devices();

  if (ndevices <= 0) {
    printf("DMDAS ERROR: no OMPC devices detected\n");
    return;
  }

  g_workers.clear();
  g_nodes.clear();

  g_workers.resize(ndevices);
  g_nodes.resize(ndevices);

  for (int device = 0; device < ndevices; ++device) {

    RuntimeNode &node = g_nodes[device];

    RuntimeWorker &worker = g_workers[device];

    node.id = device;
    node.communication.resize(ndevices);

    for (int dst = 0; dst < ndevices; ++dst)
      node.communication[dst] =
          ompc::CommunicationModel::from_environment(device, dst);

    node.workers.clear();

    worker.id = device;
    worker.device_id = device;
    worker.device_type = __kmpc_get_device_type(device);
    worker.node = &node;

    // DeviceType ABI: Shared/APITypes.h.
    constexpr int CUDA_DEVICE_TYPE = 2;
    constexpr int HSA_DEVICE_TYPE = 3;

    const bool is_gpu =
        worker.device_type == CUDA_DEVICE_TYPE ||
        worker.device_type == HSA_DEVICE_TYPE;

    worker.capacity = 1;

    fprintf(stderr,
            "[DMDAS-CAPACITY] device=%d type=%d capacity=%zu\n",
            worker.device_id, worker.device_type, worker.capacity);
    worker.peak_active = 0;
    worker.active_tasks.clear();
    worker.available_time = 0.0;
    worker.ready_queue.clear();

    node.workers.push_back(&worker);
  }

  g_compute_placement.assign(g_workers.size(), 0);

  /*
   * Start the persistent transfer workers used for asynchronous
   * data transfers.
   */
  validate_strict_perf_configuration();

  g_transfer_executor.start(8);

  std::string perf_model_dir = get_perf_model_dir();

  if (!perf_model_dir.empty()) {
    int loaded = g_perf_model.load(perf_model_dir.c_str());

    if (perf_model_strict_enabled() && loaded <= 0) {
      fprintf(stderr,
              "DMDAS PERF MODEL STRICT: cannot load calibrated model\n");
      std::abort();
    }

    if (loaded > 0) {
      /*
       * By default, preserve the existing behaviour: a model loaded
       * from disk is frozen and used only for prediction.
       *
       * In explicit training mode, however, keep the loaded
       * sufficient statistics (n, X^T X, X^T y, ...) trainable so
       * that subsequent executions can extend the model.
       */
      const char *training_env = getenv("OMPCLUSTER_PERF_MODEL_TRAINING");

      bool training = training_env != nullptr && strcmp(training_env, "0") != 0;

      g_perf_model_frozen.store(!training, std::memory_order_relaxed);

      printf("PERF MODEL: loaded %d entries (%s)\n", loaded,
             training ? "training continues" : "frozen");
    }
  }
}

bool __kmp_use_dmdas_runtime() {
  const char *env = getenv("OMPCLUSTER_SCHEDULER");

  return env && strcmp(env, "dmdas") == 0;
}

static void save_and_freeze_perf_model_locked() {
  // Strict evaluation must never overwrite a calibrated model,
  // regardless of which scheduler loaded it.
  if (perf_model_strict_enabled())
    return;

  bool was_frozen =
      g_perf_model_frozen.exchange(true, std::memory_order_relaxed);

  if (was_frozen)
    return;

  std::string perf_model_dir = get_perf_model_dir();

  if (!perf_model_dir.empty()) {
    g_perf_model.save(perf_model_dir.c_str());
  }
}

void __kmpc_dmdas_save_perf_model() {
  std::lock_guard<std::mutex> lock(dmdas_mutex);
  save_and_freeze_perf_model_locked();
}

void __kmp_dmdas_reset_for_replay() {
  std::lock_guard<std::mutex> lock(dmdas_mutex);

  g_dmdas_replaying = true;

  static int replay = 0;

  ++replay;

  if (getenv("OMPCLUSTER_DMDAS_PLACEMENT_DEBUG"))
    fprintf(stderr, "[DMDAS-REPLAY] iteration=%d\n", replay);

  if (replay == 1) {
    const char *training_env = getenv("OMPCLUSTER_PERF_MODEL_TRAINING");

    bool training = training_env != nullptr && strcmp(training_env, "0") != 0;

    if (training) {
      /*
       * Training mode spans TDG replays.  Save the current
       * sufficient statistics, but keep the model trainable so
       * later executions continue updating the same model.
       */
      std::string perf_model_dir = get_perf_model_dir();

      if (!perf_model_dir.empty()) {
        g_perf_model.save(perf_model_dir.c_str());
      }
    } else {
      /*
       * Default behaviour: learn from the first execution,
       * then freeze the model for subsequent TDG replays.
       */
      save_and_freeze_perf_model_locked();
    }
  }

  /*
   * OpenMP tasks are reused during TDG replay, so only the DMDAS
   * runtime state needs to be reset.
   */
  for (RuntimeWorker &worker : g_workers) {
    worker.ready_queue.clear();
    if (!worker.active_tasks.empty()) {
      fprintf(stderr,
              "[DMDAS-CONCURRENCY] replay with active tasks\n");
      std::abort();
    }

    fprintf(stderr,
            "[DMDAS-CONCURRENCY] device=%d peak=%zu capacity=%zu\n",
            worker.device_id, worker.peak_active, worker.capacity);

    worker.peak_active = 0;
    worker.available_time = 0.0;
  }

  for (DMDASTask *task : g_dmdas_tasks) {
    task->completed = false;
    task->submitted = false;
    task->assigned_worker = nullptr;
    task->reserved_load = 0.0;
    task->transfers.clear();

    /*
     * Re-arm asynchronous transfer state for TDG replay.
     * RuntimeScheduler::submit() will rebuild the transfer list
     * and set the definitive pending/ready state.
     */
    task->pending_transfers.store(0, std::memory_order_relaxed);

    task->transfers_started.store(false, std::memory_order_relaxed);

    task->transfers_ready.store(false, std::memory_order_relaxed);

    task->remaining_dependencies.store(
        static_cast<int>(task->predecessors.size()));
  }

  /*
   * Tasks no longer reference RuntimeTransfer objects from previous
   * executions.
   */
  g_transfer_manager.clear_finished();
  std::fill(g_compute_placement.begin(), g_compute_placement.end(), 0);

  /*
   * TEST:
   * replay starts without DMDAS locality history
   * from the previous execution.
   */
  // g_data_manager.reset_copies(); // TEMP ABLATION

  /*
   * Recompute priorities once per replay,
   * not once per submitted task.
   */
  g_scheduler.recompute_priorities();

  /*
   * Submit root tasks.
   */
  for (DMDASTask *task : g_dmdas_tasks) {
    if (task->remaining_dependencies.load() == 0) {
      g_scheduler.submit(task);
    }
  }
}

void __kmp_dmdas_run_ready_tasks() {
  scheduler_pending.store(true);

  bool expected = false;
  if (!scheduler_running.compare_exchange_strong(expected, true))
    return;

  while (true) {
    scheduler_pending.store(false);

    std::vector<std::pair<RuntimeWorker *, DMDASTask *>> to_execute;

    /*
     * Only select compute tasks whose transfers have already
     * completed. RuntimeScheduler::pick_next() enforces the
     * transfers_ready condition.
     *
     * No data movement is performed while holding dmdas_mutex.
     */
    {
      std::lock_guard<std::mutex> lock(dmdas_mutex);

      for (RuntimeWorker &worker : g_workers) {
        // pick_next independently controls execution and prefetch.
        while (true) {
          DMDASTask *task = g_scheduler.pick_next(&worker);

          if (task == nullptr)
            break;

          if (!worker.active_tasks.insert(task).second) {
            fprintf(stderr,
                    "[DMDAS-CONCURRENCY] duplicate dispatch\n");
            std::abort();
          }

          worker.peak_active = std::max(
              worker.peak_active, worker.active_tasks.size());

          task->assigned_worker = &worker;
          to_execute.emplace_back(&worker, task);
        }
      }
    }

    /*
     * Submit compute outside dmdas_mutex.
     *
     * Transfers are already complete for every task selected above,
     * so RuntimeExecutor::execute() should not block on data movement.
     * Its old transfer wait is temporarily retained as a safety check.
     */
    for (auto &[worker, task] : to_execute) {
      g_executor.execute(worker, task);
    }

    /*
     * A task completion or transfer completion arriving during this
     * pass requests another inspection of the worker queues.
     */
    if (!scheduler_pending.exchange(false))
      break;
  }

  {
    std::lock_guard<std::mutex> lock(dmdas_mutex);
  }

  scheduler_running.store(false);

  /*
   * Close the race where a completion sets scheduler_pending just
   * before scheduler_running becomes false.
   */
  if (scheduler_pending.load())
    __kmp_dmdas_run_ready_tasks();
}

static void __kmp_dmdas_task_completed(DMDASTask *task) {
  g_scheduler.task_completed(task);
}

static size_t get_target_arg_size(DMDASTask *task,
                                  const kmp_depend_info_t &dep) {
  kmp_taskdata_t *taskdata = KMP_TASK_TO_TASKDATA(task->omp_task);

  kmp_target_task_data_t *target = taskdata->td_target_info;

  void *dep_addr = reinterpret_cast<void *>(dep.base_addr);

  if (target == nullptr)
    return dep.len;

  for (int i = 0; i < target->num_args; ++i) {
    if (target->args[i] == dep_addr) {
      size_t arg_size = static_cast<size_t>(target->arg_sizes[i]);

      if (arg_size > 0)
        return arg_size;

      return dep.len;
    }
  }

  return dep.len;
}

void __kmpc_dmdas_record_kernel_time(int32_t task_id, double kernel_time) {
  std::lock_guard<std::mutex> lock(dmdas_mutex);

  auto it = g_task_id_map.find(task_id);

  if (it == g_task_id_map.end()) {

    return;
  }

  DMDASTask *task = it->second;

  if (task->assigned_worker == nullptr) {

    return;
  }

  g_perf_model.record_execution(task, task->assigned_worker, kernel_time);
}

void __kmp_dmdas_notify_task_started(kmp_task_t *omp_task) {
  std::lock_guard<std::mutex> lock(dmdas_mutex);

  auto it = g_task_map.find(omp_task);

  if (it == g_task_map.end())
    return;

  DMDASTask *task = it->second;

  if (task->model_id == 0)
    return;

  task->execution_start = std::chrono::high_resolution_clock::now();

  task->execution_started = true;
}

void __kmp_dmdas_notify_target_completed(int32_t task_id) {
  return;
  /*

      std::lock_guard<std::mutex> lock(dmdas_mutex);

      auto it = g_task_id_map.find(task_id);

      if (it == g_task_id_map.end()) {

          return;
      }

      DMDASTask *task = it->second;


      if (!task->target_started ||
          task->assigned_worker == nullptr)
          return;

      auto target_end =
          std::chrono::high_resolution_clock::now();

      double target_duration =
          std::chrono::duration<double>(
              target_end -
              task->target_start
          ).count();

      task->target_started = false;
      */
}

void __kmp_dmdas_notify_task_completed(kmp_task_t *omp_task) {
  bool launch_scheduler = false;
  {

    std::unique_lock<std::mutex> lock(dmdas_mutex);

    auto it = g_task_map.find(omp_task);

    if (it == g_task_map.end()) {
      return;
    }

    DMDASTask *task = it->second;

    // Completion must be idempotent before changing
    // residency, worker load or worker ownership.
    if (task->completed ||
        g_dmdas_cleanup_in_progress.count(task))
      return;


    /*
     * Record the execution time before modifying the worker state.
     *
     * The timestamp was recorded when DMDAS submitted the task.
     * At this point OpenMP/libomptarget has reported its completion.
     */
    if (task->assigned_worker != nullptr) {
      RuntimeWorker *worker = task->assigned_worker;

      RuntimeNode *node = worker->node;

      /*
       * Target execution time is recorded through
       * __kmpc_dmdas_record_kernel_time() for both CPU and GPU
       * target devices.  Do not record it again here.
       */

      for (size_t i = 0; i < task->deps.size(); ++i) {

        auto &dep = task->deps[i];

        if (!dep.flags.out)
          continue;

        void *addr = reinterpret_cast<void *>(dep.base_addr);

        size_t size = task->dep_sizes[i];

        RuntimeData &data = g_data_manager.get(addr, size);

        const bool allocation_only =
            task->operation == TargetOperation::DataBegin &&
            simple_mapping_operation(task) &&
            task->mappings.front().type == 0 &&
            task->mappings.front().addr == addr &&
            static_cast<size_t>(
                task->mappings.front().bytes) == size;

        if (allocation_only) {
          using FreshFn = int (*)(void *, int64_t, int64_t);

          auto consume_fresh = reinterpret_cast<FreshFn>(
              KMP_DLSYM(
                  "__tgt_target_dmdas_consume_fresh_allocation"));

          if (!consume_fresh) {
            fprintf(stderr,
                    "[DMDAS-ALLOC] missing freshness API\n");
            std::abort();
          }

          const bool fresh = consume_fresh(
              addr, static_cast<int64_t>(size), node->id);

          bool eligible =
              fresh && data.size == size &&
              !g_data_manager.has_known_valid_copy(addr, size) &&
              g_dmdas_mapping_owners.find(addr) ==
                  g_dmdas_mapping_owners.end();

          if (eligible) {
            data.allocation_only = true;

            fprintf(stderr,
                    "[DMDAS-FRESH] addr=%p bytes=%zu device=%d\n",
                    addr, size, node->id);
          } else {
            data.allocation_only = false;

            // Preserve the historical fallback for unknown mappings.
            if (!g_data_manager.has_known_valid_copy(addr, size))
              g_data_manager.write(data, node);
          }

        } else if (task->operation != TargetOperation::DataEnd) {
          g_data_manager.write(data, node);
        }
      }

      // Clean up only the last matching explicit release.
      bool cleanup = false;
      void *cleanup_addr = nullptr;
      size_t cleanup_bytes = 0;

      if (task->operation == TargetOperation::DataEnd &&
          simple_mapping_operation(task)) {

        const auto &m = task->mappings.front();
        auto owner = g_dmdas_mapping_owners.find(m.addr);

        if (owner != g_dmdas_mapping_owners.end() &&
            owner->second.worker == worker &&
            owner->second.bytes ==
                static_cast<size_t>(m.bytes) &&
            owner->second.refs == 1) {

          cleanup = true;
          cleanup_addr = m.addr;
          cleanup_bytes = static_cast<size_t>(m.bytes);
        }
      }

      complete_mapping_operation(task, worker);

      if (cleanup) {
        std::vector<int64_t> devices;

        for (const auto &w : g_workers)
          devices.push_back(w.device_id);

        g_dmdas_cleanup_in_progress.insert(task);

        lock.unlock();

        using ReleaseFn = int (*)(void *, int64_t, int64_t);

        auto release = reinterpret_cast<ReleaseFn>(
            KMP_DLSYM("__tgt_target_dmdas_release"));

        if (!release) {
          fprintf(stderr,
                  "[DMDAS-CLEANUP] missing release API\n");
          std::abort();
        }

        for (int64_t dev : devices) {
          int rc = release(
              cleanup_addr,
              static_cast<int64_t>(cleanup_bytes),
              dev);

          if (rc < 0) {
            fprintf(stderr,
                    "[DMDAS-CLEANUP] release failed "
                    "dev=%lld addr=%p\n",
                    (long long)dev, cleanup_addr);
            std::abort();
          }
        }

        lock.lock();

        RuntimeData &data =
            g_data_manager.get(cleanup_addr, cleanup_bytes);

        ++data.generation;
        data.copies.clear();
        data.allocation_only = false;

        g_dmdas_cleanup_in_progress.erase(task);

        fprintf(stderr,
                "[DMDAS-CLEANUP] addr=%p bytes=%zu\n",
                cleanup_addr, cleanup_bytes);
      }

      worker->available_time =
        std::max(0.0, worker->available_time - task->reserved_load);

    task->reserved_load = 0.0;

    if (worker->active_tasks.erase(task) != 1) {
        fprintf(stderr,
                "[DMDAS-CONCURRENCY] completion of inactive task\n");
        std::abort();
      }
    }

    /*
     * Output locations are updated before successors become ready.
     */
    g_scheduler.task_completed(task);

    /*
     * A task has completed, so a worker is available and new tasks
     * may have become ready.
     */
    scheduler_pending.store(true);
    launch_scheduler = !scheduler_running.load();
  }

  if (launch_scheduler)
    __kmp_dmdas_run_ready_tasks();
}

static void add_edge(DMDASTask *pred, DMDASTask *task) {
  if (!pred || pred == task)
    return;

  // Éviter la même arête deux fois.
  if (std::find(task->predecessors.begin(), task->predecessors.end(), pred) !=
      task->predecessors.end()) {
    return;
  }

  pred->successors.push_back(task);
  task->predecessors.push_back(pred);

  if (!pred->completed)
    task->remaining_dependencies.fetch_add(1);
}

kmp_int32 __kmp_dmdas_task_with_deps(ident_t *loc_ref, kmp_int32 gtid,
                                     kmp_task_t *new_task, kmp_int32 ndeps,
                                     kmp_depend_info_t *dep_list,
                                     kmp_int32 ndeps_noalias,
                                     kmp_depend_info_t *noalias_dep_list) {
  std::lock_guard<std::mutex> lock(dmdas_mutex);

  static bool initialized = false;

  if (!initialized) {
    kmp_info_t *thread = __kmp_threads[gtid];
    kmp_team_t *team = thread->th.th_team;
    int workers = team->t.t_nproc;

    __kmp_dmdas_init(workers);
    initialized = true;
  }

  // Prepare the DMDAS task context.
  DMDASTask *task = new DMDASTask;
  task->remaining_dependencies.store(0);
  task->submitted = false;
  task->completed = false;

  task->gtid = gtid;

  auto pending_it = g_pending_perf_features.find(gtid);

  if (pending_it != g_pending_perf_features.end()) {

    task->perf_features = std::move(pending_it->second);

    g_pending_perf_features.erase(pending_it);
  }
  task->omp_task = new_task;
  task->current_task = __kmp_threads[gtid]->th.th_current_task;
  task->instance_id = g_dmdas_tasks.size() + 1;

  kmp_taskdata_t *taskdata = KMP_TASK_TO_TASKDATA(new_task);

  g_task_id_map[taskdata->td_task_id] = task;

  if (auto *info = taskdata->td_target_info) {
    task->operation = info->operation;

    if (info->num_args > 0 &&
        info->args && info->arg_sizes && info->arg_types) {
      task->mappings.reserve(info->num_args);

      for (int i = 0; i < info->num_args; ++i) {
        task->mappings.push_back({
            info->args[i],
            info->arg_sizes[i],
            static_cast<uint64_t>(info->arg_types[i])
        });
      }
    }
  }

  task->is_target_data_task =
      taskdata->td_target_info != nullptr &&
      taskdata->td_target_info->outlined_fn_id == nullptr;


  if (taskdata->td_target_info != nullptr &&
      taskdata->td_target_info->outlined_fn_id != nullptr) {

    /*task->model_id =
        reinterpret_cast<uintptr_t>(
            taskdata->td_target_info->outlined_fn_id);*/

    task->model_id =
        get_stable_model_id(taskdata->td_target_info->outlined_fn_id);

  } else {
    task->model_id = 0;
  }

  for (int i = 0; i < ndeps; ++i) {
    task->deps.push_back(dep_list[i]);

    size_t size = get_target_arg_size(task, task->deps.back());

    task->dep_sizes.push_back(size);
  }

  g_dmdas_tasks.push_back(task);

  for (int i = 0; i < ndeps; i++) {
    kmp_depend_info_t &dep = task->deps[i];

    void *addr = reinterpret_cast<void *>(dep.base_addr);

    size_t size = task->dep_sizes[i];

    RuntimeData &data = g_data_manager.get(addr, size);

    /*
     * Another task may already have provided a more precise size for
     * the same data. RuntimeData::size stores the largest canonical
     * size known for this address.
     */
    task->dep_sizes[i] = data.size;
  }

  /*
   * NOTE: The native OpenMP dependency tracker treats an OUT/INOUT
   * following a set of readers differently from this simplified DMDAS
   * dependency model. Native links the new OUT/INOUT task to the active
   * reader set only, whereas DMDAS currently links it to both the last
   * writer and active readers. This may introduce a redundant transitive
   * edge (observed as 1025 DMDAS predecessors vs 1024 native predecessors
   * in TaskBench 32x32). It did not affect the observed TaskBench
   * execution, but should be revisited if exact dependency-graph
   * equivalence is required.
   */
  for (int i = 0; i < ndeps; ++i) {
    kmp_depend_info_t &dep = task->deps[i];

    void *addr = reinterpret_cast<void *>(dep.base_addr);

    bool is_read = dep.flags.in && !dep.flags.out;

    bool is_write = dep.flags.out;

    /*
     * A read-only dependency must wait for the last writer. The task
     * is then recorded as an active reader.
     */
    if (is_read) {
      auto writer = g_last_writer.find(addr);

      if (writer != g_last_writer.end())
        add_edge(writer->second, task);

      g_last_readers[addr].push_back(task);
    }

    /*
     * Write or inout dependency.
     *
     * A write must wait for the last writer and all active readers.
     */
    if (is_write) {
      auto writer = g_last_writer.find(addr);

      if (writer != g_last_writer.end())
        add_edge(writer->second, task);

      auto readers = g_last_readers.find(addr);

      if (readers != g_last_readers.end()) {
        for (DMDASTask *reader : readers->second)
          add_edge(reader, task);

        readers->second.clear();
      }

      g_last_writer[addr] = task;
    }
  }

  g_task_map[new_task] = task;

  if (task->remaining_dependencies.load() == 0 && task->native_ready &&
      !task->submitted) {
    g_scheduler.submit(task);
    scheduler_pending.store(true);
  }

  return TASK_CURRENT_NOT_QUEUED;
}
