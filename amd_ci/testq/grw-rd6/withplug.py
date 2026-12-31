# withplug.py PLUGINS(comma) SCRIPT args... : imports the plugins, then runs the script
import runpy, sys; sys.path.insert(0, __file__.rsplit("/", 1)[0])
for p in sys.argv[1].split(","): __import__(p)
sys.argv = sys.argv[2:]; runpy.run_path(sys.argv[0], run_name = "__main__")
