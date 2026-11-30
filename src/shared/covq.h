#ifndef COVQ_H
#define COVQ_H

#include <Eigen/Dense>

#include <atomic>
#include <bit>
#include <cstdint>
#include <cfloat>
#include <mutex>
#include <functional>
#include <vector>

struct COVQEncoder
{
	// For mapping inputs to sent indices, but only for
	// partitions with nonzero probability
	
	Eigen::MatrixXf E; // (dim x M)
	Eigen::VectorXf v; // (M x 1)

	// Maps indices of E and v to an index to send over the channel
	std::vector<uint32_t> index_map; 
};

struct COVQCodec
{
	uint32_t dim;
	uint32_t N; // channel output alphabet size
	uint32_t M; // channel input alphabet size
	uint32_t word_length;

	constexpr uint32_t in_word_length() const {
		return std::bit_width(M - 1);
	}
	constexpr uint32_t out_word_length() const {
		return std::bit_width(N - 1);
	}

	Eigen::MatrixXf codebook;
	// accumulators stay in double; see COVQTrainingContext
	Eigen::MatrixXd centroids;
	Eigen::MatrixXd probs;

	// channel matrix
	Eigen::MatrixXf P;

	COVQEncoder encoder;
};

struct COVQTrainingContext
{
	uint32_t count;
	uint32_t dim;
	uint32_t N;
	uint32_t M;

	uint32_t word_length;

	constexpr uint32_t in_word_length() const {
		return std::bit_width(M - 1);
	}
	constexpr uint32_t out_word_length() const {
		return std::bit_width(N - 1);
	}

	// map an encoder index to the uncorrupted output.
	// used for a channel with erasures, where the encoder
	// codebook differs in size from the decoder one
	uint32_t (*output_index_mapping)(uint32_t w, int word_length) = nullptr;

	Eigen::MatrixXf P;
	Eigen::MatrixXf Y;
	Eigen::MatrixXf E;
	Eigen::VectorXf v;

	// Sums over the whole dataset, so these stay in double to avoid
	// losing precision as they accumulate.
	Eigen::MatrixXd probs;
	Eigen::MatrixXd centroids;

	// number of reconstruction vectors with positive probability
	uint32_t num_possible_codepoints;
	double expected_distortion = 0;

	std::vector<uint32_t> mapping;

	std::atomic_uint64_t epoch;

	static COVQTrainingContext *create(
		const Eigen::MatrixXf& X,
		const Eigen::MatrixXf &P
	);

	void train(const Eigen::MatrixXf& X, bool log = true);
	COVQCodec *create_codec();
};

static constexpr uint32_t covq_index_mapping(const COVQTrainingContext &ctx, uint32_t i)
{
	return ctx.output_index_mapping ? ctx.output_index_mapping(i, ctx.in_word_length()) : i;
}

extern size_t covq_serialized_size(const COVQCodec &codec);
extern int covq_serialize(const COVQCodec &codec, void *buf);
extern int covq_deserialize(COVQCodec *codec, const void *buf);

extern int covq_save(const COVQCodec *codec, const char *path);
extern int covq_load(COVQCodec *codec, const char *path);

#endif // COVQ_H
