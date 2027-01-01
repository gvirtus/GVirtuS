/**
 * How much memory the arrays of cuDNN take. Their sizes are in descriptors that the library keeps, so each of these
 * costs a request: they are only for programs that leave the arrays in their own memory, see Call::Array.
 */
#pragma once
#include <cudnn.h>
#include <gvirtus/frontend/SparseObjects.h>

namespace gvirtus::frontend::dnn {
/** The stream of a handle, see Call::On(). */
const void *StreamOf(const void *handle);
/** `n` numbers of this type. */
Extent Numbers(std::int64_t n, cudnnDataType_t type);
/** In bytes; negative if unknown. */
inline std::int64_t Size(const Extent &extent) { return extent.known ? static_cast<std::int64_t>(extent.Span()) : -1; }
Extent Tensor(cudnnTensorDescriptor_t descriptor);
Extent Filter(cudnnFilterDescriptor_t descriptor);
/** The data of a recurrent network, and of an attention. */
Extent Sequences(cudnnRNNDataDescriptor_t descriptor);
Extent Sequences(cudnnSeqDataDescriptor_t descriptor);
/** The blocks of an image, one for each position of the filter. */
Extent Columns(cudnnTensorDescriptor_t image, cudnnFilterDescriptor_t filter, cudnnConvolutionDescriptor_t convolution);
/** One number for each filter. */
Extent Bias(cudnnFilterDescriptor_t filter);
/** One number for each sequence of the batch. */
Extent Costs(cudnnTensorDescriptor_t probabilities);
/** What the library does not tell of a transformation: the program declares it. */
void Transformer(cudnnSpatialTransformerDescriptor_t descriptor, cudnnDataType_t type, int dimensions,
                 const int *sizes);
Extent Theta(cudnnSpatialTransformerDescriptor_t descriptor);
Extent Coordinates(cudnnSpatialTransformerDescriptor_t descriptor);
}  // namespace gvirtus::frontend::dnn
