namespace product {
template<unsigned Head, bool Accumulate = true>
TK_DEVICE_INLINE void probabilityValue(Context &ctx) {
    multiplyValue<Head, Accumulate, q384_layout::ResultBase>(ctx);
}
} // namespace product
