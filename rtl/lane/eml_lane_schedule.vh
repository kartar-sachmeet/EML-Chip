// The lane's pipeline schedule: when each intermediate is ready, in cycles after the operands
// enter. Every module aligns its side signals to these numbers, so changing one building
// block's latency re-times the whole lane consistently.

// Building blocks.
localparam MULTIPLY_LATENCY = 4;  // operands, partial products, their sum, output (tiled_multiplier)
localparam ROM_LATENCY = 2;  // block-RAM read and output register
localparam NORMALIZE_LATENCY = 2;  // leading-one search, then the shift
localparam TABLE_LATENCY = ROM_LATENCY + 2 * MULTIPLY_LATENCY + 2;  // two Horner steps
localparam WIDE_MULTIPLY_LATENCY = MULTIPLY_LATENCY + 1;
localparam ROUND_SUM_LATENCY = 4;

// exp(a): the power of two, then cos and sin, then their products.
localparam POWER_READY = MULTIPLY_LATENCY + 2;  // ar log2 e, shifted and rounded
localparam EXP_MAGNITUDE_LATENCY = POWER_READY + TABLE_LATENCY + NORMALIZE_LATENCY + 1;
localparam QUARTER_POSITION_READY = MULTIPLY_LATENCY + 2;  // |ai| / (pi/2), rising and falling
localparam COS_SIN_LATENCY = QUARTER_POSITION_READY + TABLE_LATENCY + NORMALIZE_LATENCY
                             + WIDE_MULTIPLY_LATENCY + 1;
localparam EXPONENTIAL_LATENCY = COS_SIN_LATENCY + WIDE_MULTIPLY_LATENCY;

// Log(b). Stage 1 holds the larger and smaller parts.
localparam PARTS_ORDERED = 1;
localparam SQUARE_READY = PARTS_ORDERED + MULTIPLY_LATENCY + 2;  // |b|^2: squares, align, add
localparam LOG_POSITION_READY = SQUARE_READY + 2;  // octave, offset x and its table position
localparam HALF_LOG_READY = LOG_POSITION_READY + TABLE_LATENCY + NORMALIZE_LATENCY + WIDE_MULTIPLY_LATENCY;
localparam LOG_MAGNITUDE_LATENCY = HALF_LOG_READY + 3 + NORMALIZE_LATENCY + 1;
localparam RATIO_READY = PARTS_ORDERED + TABLE_LATENCY + MULTIPLY_LATENCY + NORMALIZE_LATENCY + 1;
localparam BASE_ANGLE_READY = RATIO_READY + 1 + TABLE_LATENCY + NORMALIZE_LATENCY + WIDE_MULTIPLY_LATENCY;
localparam ARGUMENT_LATENCY = BASE_ANGLE_READY + 2 + NORMALIZE_LATENCY + 1;
localparam LOGARITHM_LATENCY = ARGUMENT_LATENCY > LOG_MAGNITUDE_LATENCY ? ARGUMENT_LATENCY
                                                                        : LOG_MAGNITUDE_LATENCY;

localparam TERMS_READY = EXPONENTIAL_LATENCY > LOGARITHM_LATENCY ? EXPONENTIAL_LATENCY : LOGARITHM_LATENCY;
localparam LANE_LATENCY = TERMS_READY + ROUND_SUM_LATENCY;
