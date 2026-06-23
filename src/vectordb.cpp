

#include "vectordb.h"
#include <algorithm> 
#include "similarity.h" 

using namespace std;

void VectorDB::add_document(const Document& doc) {
    database.push_back(doc);
}
vector<SearchResult> VectorDB::search(const Embedding& query, int k) {
    std::vector<SearchResult> results;

    // Calculate similarity 
    for (const auto& doc : database) {
        float score = cosine_similarity(query, doc.vector);
        results.push_back({doc.id, score});
    }

    //  Sort results by score 
    sort(results.begin(), results.end(), [](const SearchResult& a, const SearchResult& b) {
        return a.score > b.score;
    });

    // 3. Keep only the top K results
    if (results.size() > (size_t)k) {
        results.resize(k);
    }

    return results;
}