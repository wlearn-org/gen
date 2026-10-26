/* SPDX-License-Identifier: Apache-2.0 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
static PyModuleDef module = {PyModuleDef_HEAD_INIT, "_native", "Gen C11 engine", -1, NULL};
PyMODINIT_FUNC PyInit__native(void) { return PyModule_Create(&module); }
