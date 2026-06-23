
cmake_minimum_required(VERSION 3.10)
project(VectorDB VERSION 1.0)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED True)

# Include directories
include_directories(include)

# Core library
add_library(vectordb_core
    src/vectordb.cpp
    src/similarity.cpp
    src/storage.cpp
  #  src/hnsw.cpp
)


# Test executable 
add_executable(test_search tests/test_search.cpp)
target_link_libraries(test_search vectordb_core)







