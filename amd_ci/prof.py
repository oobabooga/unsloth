"""cProfile of the request that compacts first."""
import sys, cProfile, pstats, io, os
src=open('temp/amd_arch/probes/archive_run.py').read()
a="        for e in gen:\n"; assert src.count(a)==1
src=src.replace(a,"        import cProfile as _cp; _p=_cp.Profile() if share>1 else None\n        if _p: _p.enable()\n"+a).replace("        end = now(); mine =","        if _p:\n            _p.disable(); import pstats as _ps; _ps.Stats(_p,stream=open('temp/amd_arch/prof.txt','w')).sort_stats('cumulative').print_stats(70)\n        end = now(); mine =",1)
sys.argv=sys.argv[0:1]+sys.argv[1:]; exec(compile(src,'temp/amd_arch/probes/archive_run.py','exec'),{'__name__':'__main__','__file__':os.path.abspath('temp/amd_arch/probes/archive_run.py')})
