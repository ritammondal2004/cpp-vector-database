
#pragma once
#include "vectordb.h"

// Returns a score between -1 and 1
float cosine_similarity(const Embedding& a, const Embedding& b);