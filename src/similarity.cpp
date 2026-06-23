
#include "similarity.h"
#include <cmath>
#include <stdexcept>

using namespace std;
                                     
float cosine_similarity(const Embedding& a, const Embedding& b) {
    if (a.size() != b.size() || a.empty()) {
        throw invalid_argument("Vectors must have the same non-zero dimension.");
    }
            
    float dot_product = 0.0f;
    float norm_a = 0.0f;
    float norm_b = 0.0f;

    for (size_t i = 0; i < a.size(); ++i) {
        dot_product += a[i] * b[i];              
        norm_a += a[i] * a[i];                 
        norm_b += b[i] * b[i];              
    }                                         
    // Prevent division by zero
    if (norm_a == 0.0f || norm_b == 0.0f) return 0.0f;
                                                              
    return dot_product / (sqrt(norm_a) * sqrt(norm_b));         
}