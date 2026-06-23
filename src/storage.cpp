
#pragma once

#include <vector>
#include <string>
#include <cstdint>
#include "../include/storage.h"

#include <fstream>
#include <stdexcept>

std::vector<Document>
load_dataset(const std::string& filename)
{
    std::ifstream file(filename, std::ios::binary);

    if (!file)
    {
        throw std::runtime_error(
            "Failed to open file: " + filename
        );
    }

    std::vector<Document> documents;

    while (true)
    {
        Document doc;
        uint64_t doc_id;
        uint32_t dimension;
        uint32_t text_length;

        file.read(
            reinterpret_cast<char*>(&doc_id),
            sizeof(doc_id)
        );

        if (!file)
            break;

        file.read(
            reinterpret_cast<char*>(&dimension),
            sizeof(dimension)
        );

        Embedding embedding(dimension);

        file.read(
            reinterpret_cast<char*>(embedding.data()),
            dimension * sizeof(float)
        );
        file.read(
            reinterpret_cast<char*>(&text_length),
            sizeof(text_length)
        );

        std::string text(text_length, '\0');

        file.read(
            text.data(),
            text_length
        );

        doc.id = doc_id;
        doc.vector = std::move(embedding);
        doc.text_metadata = std::move(text);

        documents.push_back(std::move(doc));
    }

    return documents;
}