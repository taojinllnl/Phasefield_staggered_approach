##
#  CMake script for the phase-field staggered approach:
##

# Set the name of the project and target:
SET(TARGET "main")

# Declare all source files the target consists of. Here, this is only
# the one step-X.cc file, but as you expand your project you may wish
# to add other source files as well. If your project becomes much larger,
# you may want to either replace the following statement by something like
#  FILE(GLOB_RECURSE TARGET_SRC  "source/*.cc")
#  FILE(GLOB_RECURSE TARGET_INC  "include/*.h")
#  SET(TARGET_SRC ${TARGET_SRC}  ${TARGET_INC})
# or switch altogether to the large project CMakeLists.txt file discussed
# in the "CMake in user projects" page accessible from the "User info"
# page of the documentation.
SET(TARGET_SRC
  ${TARGET}.cc
  source/SpectrumDecomposition.cc
  source/DirectSolver.cc
  source/Parameters.cc
  source/solver_setup.cc
  source/solver_assembly.cc
  source/solver_solve.cc
  source/solver_acceleration.cc
  source/solver_output.cc
  source/solver_run.cc
  )

# Usually, you will not need to modify anything beyond this point...

CMAKE_MINIMUM_REQUIRED(VERSION 3.5.0)

# Out-of-source builds only, e.g.
#   cmake -S . -B build -DDEAL_II_DIR=/path/to/deal.II && make -C build
IF("${CMAKE_SOURCE_DIR}" STREQUAL "${CMAKE_BINARY_DIR}")
  MESSAGE(FATAL_ERROR "\n"
    "*** In-source builds are not supported. ***\n"
    "Build in a separate folder, e.g.\n"
    "  cmake -S . -B build -DDEAL_II_DIR=/path/to/deal.II\n"
    "  make -C build\n"
    "and remove the CMakeCache.txt and CMakeFiles/ just created here."
    )
ENDIF()

FIND_PACKAGE(deal.II
  HINTS ${deal.II_DIR} ${DEAL_II_DIR} ../ ../../ $ENV{DEAL_II_DIR}
  )
IF(NOT ${deal.II_FOUND})
  MESSAGE(FATAL_ERROR "\n"
    "*** Could not locate a (sufficiently recent) version of deal.II. ***\n\n"
    "You may want to either pass a flag -DDEAL_II_DIR=/path/to/deal.II to cmake\n"
    "or set an environment variable \"DEAL_II_DIR\" that contains this path."
    )
ENDIF()

DEAL_II_INITIALIZE_CACHED_VARIABLES()
PROJECT(${TARGET})
DEAL_II_INVOKE_AUTOPILOT()

# SuiteSparse (CHOLMOD and UMFPACK) for the direct solver in DirectSolver.cc.
# These should be the same libraries deal.II was configured with.
FIND_PATH(SUITESPARSE_INCLUDE_DIR cholmod.h umfpack.h
  PATH_SUFFIXES suitesparse
  )
FIND_LIBRARY(CHOLMOD_LIBRARY cholmod)
FIND_LIBRARY(UMFPACK_LIBRARY umfpack)
IF(NOT SUITESPARSE_INCLUDE_DIR OR NOT CHOLMOD_LIBRARY OR NOT UMFPACK_LIBRARY)
  MESSAGE(FATAL_ERROR "\n"
    "*** Could not find SuiteSparse (CHOLMOD and UMFPACK). ***\n"
    "Install it (e.g. libsuitesparse-dev) or pass -DSUITESPARSE_INCLUDE_DIR,\n"
    "-DCHOLMOD_LIBRARY and -DUMFPACK_LIBRARY to cmake."
    )
ENDIF()
TARGET_INCLUDE_DIRECTORIES(${TARGET} PRIVATE ${SUITESPARSE_INCLUDE_DIR}
  ${CMAKE_SOURCE_DIR}/source)
TARGET_LINK_LIBRARIES(${TARGET} ${CHOLMOD_LIBRARY} ${UMFPACK_LIBRARY})

# Unit tests of the pointwise constitutive code against finite differences
# (unit_tests/unit_tests.cc), built with make, run with ctest -R unit
ADD_EXECUTABLE(run_unit_tests unit_tests/unit_tests.cc
  source/SpectrumDecomposition.cc source/Parameters.cc)
DEAL_II_SETUP_TARGET(run_unit_tests)
TARGET_INCLUDE_DIRECTORIES(run_unit_tests PRIVATE ${CMAKE_SOURCE_DIR}/source)

# Regression runs (see regression/run_test.py), in the build folder:
# make && ctest -j6; REGRESSION_EXACT=1 ctest -j6 requires bitwise identical
# results
# Each case runs in its own folder regression_runs/<case>/, so the cases can
# run in parallel (ctest -j); ctest starts the longest ones first from the
# second run on (timings in Testing/Temporary/CTestCostData.txt).
ENABLE_TESTING()
FIND_PACKAGE(Python3 REQUIRED COMPONENTS Interpreter)
FOREACH(_case bar_exponential_onset bar_restart tension_coarse
               tension_previous_step bar_at1_previous_step
               bar_surface_traction)
  ADD_TEST(NAME ${_case}
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/regression/run_test.py
            ${_case} --binary $<TARGET_FILE:${TARGET}>)
  SET_TESTS_PROPERTIES(${_case} PROPERTIES TIMEOUT 1800)
ENDFOREACH()
ADD_TEST(NAME unit_tests COMMAND $<TARGET_FILE:run_unit_tests>)
