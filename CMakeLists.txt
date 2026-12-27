cmake_minimum_required(VERSION 3.20)
project(voidlistener VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(VL_ENABLE_CUDA "Enable CUDA language support for GPU kernels" ON)
set(VL_HAVE_CUDA OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)


if(VL_ENABLE_CUDA)
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(VL_CUDA_ARCH "native" CACHE STRING "CUDA architectures to build (e.g. native, 89)")
    set(CMAKE_CUDA_ARCHITECTURES "${VL_CUDA_ARCH}")
    set(VL_HAVE_CUDA ON)
    message(STATUS "voidlistener: CUDA enabled (${CMAKE_CUDA_COMPILER}, arch=${CMAKE_CUDA_ARCHITECTURES})")
    find_package(CUDAToolkit REQUIRED)
  else()
    message(STATUS "voidlistener: CUDA compiler not found - building CPU-only readers")
  endif()
endif()

# ---- cfitsio (required for PSRFITS support) ----
find_path(CFITSIO_INCLUDE_DIR
  NAMES fitsio.h
  HINTS
    $ENV{CFITSIO_DIR}/include
    $ENV{HOME}/Pulsar/cfitsio/include
    /usr/local/include
    /usr/include
  PATH_SUFFIXES cfitsio
)
find_library(CFITSIO_LIBRARY
  NAMES cfitsio
  HINTS
    $ENV{CFITSIO_DIR}/lib
    $ENV{HOME}/Pulsar/cfitsio/lib
    /usr/local/lib
    /usr/lib
    /usr/lib/x86_64-linux-gnu
)
if(NOT CFITSIO_INCLUDE_DIR OR NOT CFITSIO_LIBRARY)
  message(FATAL_ERROR
    "cfitsio not found. Set CFITSIO_DIR or pass "
    "-DCFITSIO_INCLUDE_DIR=... -DCFITSIO_LIBRARY=...")
endif()
message(STATUS "cfitsio include: ${CFITSIO_INCLUDE_DIR}")
message(STATUS "cfitsio library: ${CFITSIO_LIBRARY}")

get_filename_component(CFITSIO_LIB_DIR "${CFITSIO_LIBRARY}" DIRECTORY)

# ---- core library ----
add_library(voidlistener_core STATIC
  src/io/data_source.cpp
  src/io/sigproc_reader.cpp
  src/io/fits_reader.cpp
  src/core/barycentric.cpp
  src/core/rfi_mask.cpp
)
target_include_directories(voidlistener_core
  PUBLIC  ${CMAKE_CURRENT_SOURCE_DIR}/include
  PRIVATE ${CFITSIO_INCLUDE_DIR}
)
target_link_libraries(voidlistener_core PUBLIC ${CFITSIO_LIBRARY})
target_compile_options(voidlistener_core PRIVATE -Wall -Wextra)
set_target_properties(voidlistener_core PROPERTIES
  BUILD_RPATH "${CFITSIO_LIB_DIR}"
  INSTALL_RPATH "${CFITSIO_LIB_DIR}"
)

# ---- applications ----
add_executable(voidheader apps/voidheader.cpp)
target_link_libraries(voidheader PRIVATE voidlistener_core)
set_target_properties(voidheader PROPERTIES
  BUILD_RPATH "${CFITSIO_LIB_DIR}"
  INSTALL_RPATH "${CFITSIO_LIB_DIR}"
)

# ---- GPU core library + tools ----
if(VL_HAVE_CUDA)
  add_library(voidlistener_cuda STATIC
    src/core/gpu_processor.cu
  )
  target_include_directories(voidlistener_cuda PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(voidlistener_cuda PUBLIC voidlistener_core CUDA::cudart CUDA::cufft)
  target_compile_options(voidlistener_cuda PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>
  )
  set_target_properties(voidlistener_cuda PROPERTIES
    BUILD_RPATH "${CFITSIO_LIB_DIR}"
    INSTALL_RPATH "${CFITSIO_LIB_DIR}"
  )

  add_executable(voidprep apps/voidprep.cpp)
  target_link_libraries(voidprep PRIVATE voidlistener_cuda)
  set_target_properties(voidprep PROPERTIES
    BUILD_RPATH "${CFITSIO_LIB_DIR}"
    INSTALL_RPATH "${CFITSIO_LIB_DIR}"
  )

  add_executable(voidsearch apps/voidsearch.cpp)
  target_link_libraries(voidsearch PRIVATE voidlistener_cuda)
  set_target_properties(voidsearch PROPERTIES
    BUILD_RPATH "${CFITSIO_LIB_DIR}"
    INSTALL_RPATH "${CFITSIO_LIB_DIR}"
  )

  add_executable(voidcand apps/voidcand.cpp)
  target_link_libraries(voidcand PRIVATE voidlistener_cuda)
  set_target_properties(voidcand PROPERTIES
    BUILD_RPATH "${CFITSIO_LIB_DIR}"
    INSTALL_RPATH "${CFITSIO_LIB_DIR}"
  )

  add_executable(voidsp apps/voidsp.cpp)
  target_link_libraries(voidsp PRIVATE voidlistener_cuda)
  set_target_properties(voidsp PROPERTIES
    BUILD_RPATH "${CFITSIO_LIB_DIR}"
    INSTALL_RPATH "${CFITSIO_LIB_DIR}"
  )

  add_executable(voidrfi apps/voidrfi.cpp)
  target_link_libraries(voidrfi PRIVATE voidlistener_cuda)
  set_target_properties(voidrfi PROPERTIES
    BUILD_RPATH "${CFITSIO_LIB_DIR}"
    INSTALL_RPATH "${CFITSIO_LIB_DIR}"
  )
endif()

# ---- tests ----
include(CTest)
if(BUILD_TESTING)
  add_executable(test_io tests/test_io.cpp)
  target_link_libraries(test_io PRIVATE voidlistener_core ${CFITSIO_LIBRARY})
  target_include_directories(test_io PRIVATE ${CFITSIO_INCLUDE_DIR})

  add_executable(test_barycentric tests/test_barycentric.cpp)
  target_link_libraries(test_barycentric PRIVATE voidlistener_core)
  set_target_properties(test_barycentric PROPERTIES
    BUILD_RPATH "${CFITSIO_LIB_DIR}"
    INSTALL_RPATH "${CFITSIO_LIB_DIR}"
  )
  add_test(NAME test_barycentric COMMAND test_barycentric)

  set(TUTORIAL_FIL_DEFAULT
      "$ENV{HOME}/Desktop/pulsar_code/search/peasoup/examples/sample_data/tutorial.fil")
  set(TUTORIAL_FIL "${TUTORIAL_FIL_DEFAULT}" CACHE FILEPATH
      "Path to a SIGPROC filterbank fixture used by test_io")
  if(EXISTS "${TUTORIAL_FIL}")
    add_test(NAME test_io COMMAND test_io)
    set_tests_properties(test_io PROPERTIES
      ENVIRONMENT "VL_TUTORIAL_FIL=${TUTORIAL_FIL}")
  else()
    add_test(NAME test_io COMMAND test_io)
  endif()

  if(VL_HAVE_CUDA)
    add_executable(test_gpu tests/test_gpu.cpp)
    target_link_libraries(test_gpu PRIVATE voidlistener_cuda)
    set_target_properties(test_gpu PROPERTIES
      BUILD_RPATH "${CFITSIO_LIB_DIR}"
      INSTALL_RPATH "${CFITSIO_LIB_DIR}"
    )
    add_test(NAME test_gpu COMMAND test_gpu)
  endif()
endif()
