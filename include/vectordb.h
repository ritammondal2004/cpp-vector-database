
#pragma once
#include <vector>
#include <string>

#include <cstdint>
// #include "similarity.h"

using namespace std;

using Embedding = vector<float>;       
                                          
struct Document {
    uint64_t id;                 // Unique ID for the document
    std::string text_metadata;   // The original text 
    Embedding vector;            // The numerical representation
};

//  what we send back to the user after a search
struct SearchResult {
    uint64_t document_id;
    float score;                 // How close this result is to the query
};

class VectorDB {
private:
    vector<Document> database;

public:

    void add_document(const Document& doc);

    // Perform a naive O(N) search to find the top K most similar vectors
    vector<SearchResult> search(const Embedding& query, int k);
};

