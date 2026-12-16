// this should take a file path (ex. weights/model.safetensors) and then 
// pull the weights, and it should maintain that memory (probably a dictionary)
// then we can use the loader to access this memory and the branches/extensions
// and pass further down into more layers

#pragma once 

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

typedef struct tensor_info {
    std::vector<size_t> shape;
    const uint8_t* start_mem_addr; // where the tensor's bytes start
    size_t nbytes; // how many bytes

    size_t numel() const; 
} tensor_info;


class Loader {
    private: 
        uint8_t* base_addr;
        size_t safetensors_size;
        std::unordered_map<std::string, tensor_info> tensors;
    public:
        Loader(const std::string& file_path);
        ~Loader();
        tensor_info get(const std::string& layer_weight_name) const;

        Loader(const Loader&) = delete;
        Loader& operator=(const Loader&) = delete;
};