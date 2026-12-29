import os,resource,subprocess,sys,time
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
t=time.perf_counter(); p=subprocess.run(sys.argv[1:]); r=resource.getrusage(resource.RUSAGE_CHILDREN);print(f'process_elapsed_s={time.perf_counter()-t:.6f} child_user_s={r.ru_utime:.6f} child_system_s={r.ru_stime:.6f} maxRSS_KiB={r.ru_maxrss}',flush=True);sys.exit(p.returncode)
