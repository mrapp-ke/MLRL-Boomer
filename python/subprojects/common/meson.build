project('common', 'cython', 'cpp', meson_version : '>=1.11')

# Source files
cython_dir = 'cython'
cython_module_names = [
    'example_weights',
    'feature_binning',
    'feature_info',
    'feature_matrix',
    'feature_sampling',
    'instance_sampling',
    'label_matrix',
    'learner',
    'learner_classification',
    'learner_regression',
    'multi_threading',
    'output_matrix',
    'output_sampling',
    'output_space_info',
    'package_info',
    'partition_sampling',
    'post_optimization',
    'prediction',
    'probability_calibration',
    'regression_matrix',
    'rng',
    'rule_induction',
    'rule_model',
    'stopping_criterion'
]

# Dependencies
python = import('python').find_installation()
python_dep = python.dependency()
numpy_cmd = run_command(python.full_path(), '-c', 'import numpy; print(numpy.get_include())', check : true )
numpy_dep = declare_dependency(include_directories : include_directories(numpy_cmd.stdout().strip()))

cpp = meson.get_compiler('cpp')
cpp_dir = '../../../cpp/'
cpp_build_dir = cpp_dir / 'build/subprojects/common/'
common_lib = cpp.find_library('mlrlcommon', dirs : meson.current_source_dir() / cpp_build_dir)
common_include_directories = [
    cpp_build_dir,
    cpp_dir / 'subprojects/common/include/'
]

xsimd_include_dir = cpp_dir / 'subprojects/xsimd/include/'
fs = import('fs')

if fs.is_dir(xsimd_include_dir)
    common_include_directories += xsimd_include_dir
endif

common_include = declare_dependency(include_directories : common_include_directories)

dependencies = [
    python_dep,
    numpy_dep,
    common_lib,
    common_include
]

# Cython compiler arguments
cython_options = [
    'cython_language=cpp',
    'cython_version=3'
]

cython_args = [
    '-I', meson.current_source_dir()
]

# C++ compiler arguments
cpp_args = [
    '-DNPY_NO_DEPRECATED_API=NPY_1_7_API_VERSION'
]

# Directory into which the extension modules and Python source files should be installed
package_dir = 'mlrl' / meson.project_name()
install_dir = meson.current_source_dir() / package_dir / cython_dir

# Extension modules
rpath = '$ORIGIN'

if host_machine.system() == 'darwin'
    rpath = '@loader_path'
endif

foreach module_name : cython_module_names
    pyx_file = package_dir / cython_dir / module_name + '.pyx'
    python.extension_module(module_name, pyx_file, dependencies : dependencies, override_options : cython_options,
                            cpp_args : cpp_args, install : true, install_dir : install_dir, install_rpath : rpath)
endforeach
