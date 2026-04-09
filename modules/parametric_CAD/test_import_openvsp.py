import sys, importlib, pkgutil, traceback

# Prepend the OpenVSP extracted 'python' folder so Python can find the package
sys.path.insert(0, r'C:\Users\Uporabnik\Downloads\OpenVSP-3.47.0-win64\python')

try:
    m = importlib.import_module('openvsp')
    print('FOUND', getattr(m, '__file__', m))
    try:
        print('package __path__:', list(m.__path__))
        print('submodules:', [p.name for p in pkgutil.iter_modules(m.__path__)])
    except Exception as e:
        print('path/iter error:', e)
except Exception:
    traceback.print_exc()

print('sys.path[:6]=', sys.path[:6])
