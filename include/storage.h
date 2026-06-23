#pragma once

#include "vectordb.h"
#include <vector>
#include <string>

// Load a binary dataset of documents (id, embedding vector, text metadata)
std::vector<Document> load_dataset(const std::string& filename);
