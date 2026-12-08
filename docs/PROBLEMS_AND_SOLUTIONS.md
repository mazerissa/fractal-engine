# Problems & Solutions

## 1. CMake couldn't find Visual Studio

**Problem:** CMake couldn't find the Visual Studio 2022 compiler. `cl.exe` was also missing.

**Cause:** C++ build tools weren't installed.

**Solution:** Installed Visual Studio 2026 Build Tools with the Desktop development with C++ workload.

**Result:** `cl.exe` is now detected in the Developer Command Prompt.
