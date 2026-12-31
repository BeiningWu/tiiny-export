#pragma once

namespace tiiny::ffn {
enum class Exchange { GM,
                      SM };
enum class Prefetch { AfterGather,
                      BeforeGather,
                      BeforePack };
enum class Slots { Separate,
                   Reset,
                   Reuse };
} // namespace tiiny::ffn
