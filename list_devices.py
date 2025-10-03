# list_devices.py
import importlib

def probe(modname):
    try:
        m = importlib.import_module(modname)
    except Exception as e:
        print(f"[MISS] import {modname}: {e}")
        return None
    print(f"\n[OK] import {modname}")
    names = [n for n in dir(m) if any(k in n.lower() for k in ("device", "open", "enum", "list", "scan"))]
    print("  symbols:", names)
    # Try common enumeration functions
    for fn in ("enumerate_devices", "get_device_list", "get_list", "list_devices", "scan"):
        if hasattr(m, fn):
            try:
                devs = getattr(m, fn)()
                print(f"  {fn}() -> {devs}")
            except Exception as e:
                print(f"  {fn}() failed: {e}")
    return m

mods = ["ifxradarsdk.ltr11", "ifxradarsdk.fmcw", "ifxradarsdk.cw"]
for mod in mods:
    probe(mod)