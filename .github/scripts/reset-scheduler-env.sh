# Reset scheduler configuration without changing MPI or hardware settings.
while IFS= read -r scheduler_var; do
    case "$scheduler_var" in
        OMPCLUSTER_SCHEDULER|OMPCLUSTER_DMDAS_*|OMPCLUSTER_HEFT_*|\
        OMPCLUSTER_PERF_*|OMPCLUSTER_INITIAL_*|\
        OMPCLUSTER_RESCHEDULING_INTERVAL|OMPCLUSTER_INTERPOLATION_TYPE|\
        OMPCLUSTER_TASK_GRAPH_DUMP_PATH)
            unset "$scheduler_var"
            ;;
    esac
done < <(compgen -e)
unset scheduler_var KMP_MAX_TDGS
