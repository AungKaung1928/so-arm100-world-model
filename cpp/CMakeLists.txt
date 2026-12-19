cmake_minimum_required(VERSION 3.16)
project(wm_infer CXX)
set(CMAKE_CXX_STANDARD 17)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
# ONNX Runtime C++ release (same version as the Python wheel that checked the graph, 1.30.0).
set(ORT_DIR "" CACHE PATH "unpacked onnxruntime-linux-x64-1.30.0 (include/, lib/)")
# ORT_LIB: dir with the shared library. The pip wheel's onnxruntime/capi/ has libonnxruntime.so.1.30.0
# (manylinux build), usable where a prebuilt release needs a newer libstdc++ than the system has.
set(ORT_LIB "${ORT_DIR}/lib" CACHE PATH "dir with libonnxruntime.so")
find_library(ONNXRUNTIME NAMES onnxruntime libonnxruntime.so.1.30.0 PATHS ${ORT_LIB} NO_DEFAULT_PATH REQUIRED)
add_executable(wm_infer wm_infer.cpp)
# release tarball: include/*.h; package layout: include/onnxruntime/core/session/*.h
target_include_directories(wm_infer SYSTEM PRIVATE ${ORT_DIR}/include ${ORT_DIR}/include/onnxruntime/core/session)
target_link_libraries(wm_infer ${ONNXRUNTIME})
# The wheel has no libonnxruntime.so.1 (the SONAME): link it inside the build dir.
file(MAKE_DIRECTORY ${CMAKE_BINARY_DIR}/ort)
file(CREATE_LINK ${ONNXRUNTIME} ${CMAKE_BINARY_DIR}/ort/libonnxruntime.so.1 SYMBOLIC)
set_target_properties(wm_infer PROPERTIES BUILD_RPATH "${CMAKE_BINARY_DIR}/ort;${ORT_LIB}")
