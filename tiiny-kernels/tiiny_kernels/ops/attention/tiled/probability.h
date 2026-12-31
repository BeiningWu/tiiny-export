namespace pv {
template<unsigned Index>
HDPL_KEYWORD_DEVICE void issueTranspose() {
    // Six 64-row probability slices share two FP16 transpose buffers.
    // The caller drains both HMFP8 converters before reusing a buffer.
    static_assert(Index < 6);
    constexpr uint64_t done = Index ? 241 + (Index - 1) * 34 : 223;
    constexpr uint64_t src = Index * 8192, dst = 98304 + (Index % 2) * 8192;
    tiiny::dma::transpose64x1024<src, dst, done>();
}

template<unsigned Index>
HDPL_KEYWORD_DEVICE void transpose();

template<>
HDPL_KEYWORD_DEVICE void transpose<0>() {
    issueTranspose<0>();
}

template<>
HDPL_KEYWORD_DEVICE void transpose<1>() {
    issueTranspose<1>();
}

template<>
HDPL_KEYWORD_DEVICE void transpose<2>() {
    issueTranspose<2>();
}

template<>
HDPL_KEYWORD_DEVICE void transpose<3>() {
    issueTranspose<3>();
}

template<>
HDPL_KEYWORD_DEVICE void transpose<4>() {
    issueTranspose<4>();
}

template<>
HDPL_KEYWORD_DEVICE void transpose<5>() {
    issueTranspose<5>();
}
} // namespace pv
