#include <stddef.h>
#include <string.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

static inline int max_int(int a, int b) { return a > b ? a : b; }
static inline int min_int(int a, int b) { return a < b ? a : b; }

static inline int ceil_div_pos(int num, int den) {
    return (num <= 0) ? 0 : (num + den - 1) / den;
}

EXPORT void conv2d_forward_f32(
    const float* X,
    const float* W,
    const float* b,
    float* Y,
    int N,
    int C_in,
    int H,
    int W_in,
    int C_out,
    int kH,
    int kW,
    int stride,
    int pad,
    int H_out,
    int W_out
) {
    const size_t out_plane = (size_t)H_out * (size_t)W_out;
    const size_t in_plane = (size_t)H * (size_t)W_in;

    for (int n = 0; n < N; ++n) {
        const float* x_n = X + (size_t)n * (size_t)C_in * in_plane;
        float* y_n = Y + (size_t)n * (size_t)C_out * out_plane;

        for (int co = 0; co < C_out; ++co) {
            float* y_nco = y_n + (size_t)co * out_plane;
            const float bias = b ? b[co] : 0.0f;
            for (size_t idx = 0; idx < out_plane; ++idx) {
                y_nco[idx] = bias;
            }

            const float* w_co = W + (size_t)co * (size_t)C_in * (size_t)kH * (size_t)kW;

            for (int ci = 0; ci < C_in; ++ci) {
                const float* x_nci = x_n + (size_t)ci * in_plane;
                const float* w_coci = w_co + (size_t)ci * (size_t)kH * (size_t)kW;

                for (int kh = 0; kh < kH; ++kh) {
                    const int oh_start = max_int(0, ceil_div_pos(pad - kh, stride));
                    const int oh_end = min_int(H_out, ceil_div_pos(H + pad - kh, stride));
                    if (oh_start >= oh_end) continue;

                    for (int kw = 0; kw < kW; ++kw) {
                        const float w_val = w_coci[(size_t)kh * (size_t)kW + (size_t)kw];
                        const int ow_start = max_int(0, ceil_div_pos(pad - kw, stride));
                        const int ow_end = min_int(W_out, ceil_div_pos(W_in + pad - kw, stride));
                        if (ow_start >= ow_end) continue;

                        if (stride == 1) {
                            for (int oh = oh_start; oh < oh_end; ++oh) {
                                const int ih = oh - pad + kh;
                                const float* x_row = x_nci + (size_t)ih * (size_t)W_in + (kw - pad);
                                float* y_row = y_nco + (size_t)oh * (size_t)W_out;
                                for (int ow = ow_start; ow < ow_end; ++ow) {
                                    y_row[ow] += w_val * x_row[ow];
                                }
                            }
                        } else {
                            for (int oh = oh_start; oh < oh_end; ++oh) {
                                const int ih = oh * stride - pad + kh;
                                const float* x_row = x_nci + (size_t)ih * (size_t)W_in;
                                float* y_row = y_nco + (size_t)oh * (size_t)W_out;
                                for (int ow = ow_start; ow < ow_end; ++ow) {
                                    const int iw = ow * stride - pad + kw;
                                    y_row[ow] += w_val * x_row[iw];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

EXPORT void conv2d_backward_f32(
    const float* X,
    const float* W,
    const float* dY,
    float* dX,
    float* dW,
    float* db,
    int N,
    int C_in,
    int H,
    int W_in,
    int C_out,
    int kH,
    int kW,
    int stride,
    int pad,
    int H_out,
    int W_out
) {
    const size_t out_plane = (size_t)H_out * (size_t)W_out;
    const size_t in_plane = (size_t)H * (size_t)W_in;
    const size_t w_size = (size_t)C_out * (size_t)C_in * (size_t)kH * (size_t)kW;

    memset(dX, 0, (size_t)N * (size_t)C_in * in_plane * sizeof(float));
    memset(dW, 0, w_size * sizeof(float));
    if (db) {
        memset(db, 0, (size_t)C_out * sizeof(float));
    }

    for (int n = 0; n < N; ++n) {
        const float* x_n = X + (size_t)n * (size_t)C_in * in_plane;
        float* dx_n = dX + (size_t)n * (size_t)C_in * in_plane;
        const float* dy_n = dY + (size_t)n * (size_t)C_out * out_plane;

        for (int co = 0; co < C_out; ++co) {
            const float* dy_nco = dy_n + (size_t)co * out_plane;
            if (db) {
                float b_acc = 0.0f;
                for (size_t idx = 0; idx < out_plane; ++idx) {
                    b_acc += dy_nco[idx];
                }
                db[co] += b_acc;
            }

            const float* w_co = W + (size_t)co * (size_t)C_in * (size_t)kH * (size_t)kW;
            float* dw_co = dW + (size_t)co * (size_t)C_in * (size_t)kH * (size_t)kW;

            for (int ci = 0; ci < C_in; ++ci) {
                const float* x_nci = x_n + (size_t)ci * in_plane;
                float* dx_nci = dx_n + (size_t)ci * in_plane;
                const float* w_coci = w_co + (size_t)ci * (size_t)kH * (size_t)kW;
                float* dw_coci = dw_co + (size_t)ci * (size_t)kH * (size_t)kW;

                for (int kh = 0; kh < kH; ++kh) {
                    const int oh_start = max_int(0, ceil_div_pos(pad - kh, stride));
                    const int oh_end = min_int(H_out, ceil_div_pos(H + pad - kh, stride));
                    if (oh_start >= oh_end) continue;

                    for (int kw = 0; kw < kW; ++kw) {
                        const float w_val = w_coci[(size_t)kh * (size_t)kW + (size_t)kw];
                        float dw_acc = 0.0f;
                        const int ow_start = max_int(0, ceil_div_pos(pad - kw, stride));
                        const int ow_end = min_int(W_out, ceil_div_pos(W_in + pad - kw, stride));
                        if (ow_start >= ow_end) continue;

                        if (stride == 1) {
                            for (int oh = oh_start; oh < oh_end; ++oh) {
                                const int ih = oh - pad + kh;
                                const float* x_row = x_nci + (size_t)ih * (size_t)W_in + (kw - pad);
                                float* dx_row = dx_nci + (size_t)ih * (size_t)W_in + (kw - pad);
                                const float* dy_row = dy_nco + (size_t)oh * (size_t)W_out;
                                for (int ow = ow_start; ow < ow_end; ++ow) {
                                    const float dy_v = dy_row[ow];
                                    dw_acc += dy_v * x_row[ow];
                                    dx_row[ow] += w_val * dy_v;
                                }
                            }
                        } else {
                            for (int oh = oh_start; oh < oh_end; ++oh) {
                                const int ih = oh * stride - pad + kh;
                                const float* x_row = x_nci + (size_t)ih * (size_t)W_in;
                                float* dx_row = dx_nci + (size_t)ih * (size_t)W_in;
                                const float* dy_row = dy_nco + (size_t)oh * (size_t)W_out;
                                for (int ow = ow_start; ow < ow_end; ++ow) {
                                    const int iw = ow * stride - pad + kw;
                                    const float dy_v = dy_row[ow];
                                    dw_acc += dy_v * x_row[iw];
                                    dx_row[iw] += w_val * dy_v;
                                }
                            }
                        }
                        dw_coci[(size_t)kh * (size_t)kW + (size_t)kw] += dw_acc;
                    }
                }
            }
        }
    }
}

EXPORT void conv2d_forward_f64(
    const double* X,
    const double* W,
    const double* b,
    double* Y,
    int N,
    int C_in,
    int H,
    int W_in,
    int C_out,
    int kH,
    int kW,
    int stride,
    int pad,
    int H_out,
    int W_out
) {
    const size_t out_plane = (size_t)H_out * (size_t)W_out;
    const size_t in_plane = (size_t)H * (size_t)W_in;

    for (int n = 0; n < N; ++n) {
        const double* x_n = X + (size_t)n * (size_t)C_in * in_plane;
        double* y_n = Y + (size_t)n * (size_t)C_out * out_plane;

        for (int co = 0; co < C_out; ++co) {
            double* y_nco = y_n + (size_t)co * out_plane;
            const double bias = b ? b[co] : 0.0;
            for (size_t idx = 0; idx < out_plane; ++idx) {
                y_nco[idx] = bias;
            }
            const double* w_co = W + (size_t)co * (size_t)C_in * (size_t)kH * (size_t)kW;

            for (int ci = 0; ci < C_in; ++ci) {
                const double* x_nci = x_n + (size_t)ci * in_plane;
                const double* w_coci = w_co + (size_t)ci * (size_t)kH * (size_t)kW;
                for (int kh = 0; kh < kH; ++kh) {
                    const int oh_start = max_int(0, ceil_div_pos(pad - kh, stride));
                    const int oh_end = min_int(H_out, ceil_div_pos(H + pad - kh, stride));
                    if (oh_start >= oh_end) continue;
                    for (int kw = 0; kw < kW; ++kw) {
                        const double w_val = w_coci[(size_t)kh * (size_t)kW + (size_t)kw];
                        const int ow_start = max_int(0, ceil_div_pos(pad - kw, stride));
                        const int ow_end = min_int(W_out, ceil_div_pos(W_in + pad - kw, stride));
                        if (ow_start >= ow_end) continue;
                        for (int oh = oh_start; oh < oh_end; ++oh) {
                            const int ih = oh * stride - pad + kh;
                            const double* x_row = x_nci + (size_t)ih * (size_t)W_in;
                            double* y_row = y_nco + (size_t)oh * (size_t)W_out;
                            for (int ow = ow_start; ow < ow_end; ++ow) {
                                const int iw = ow * stride - pad + kw;
                                y_row[ow] += w_val * x_row[iw];
                            }
                        }
                    }
                }
            }
        }
    }
}

EXPORT void conv2d_backward_f64(
    const double* X,
    const double* W,
    const double* dY,
    double* dX,
    double* dW,
    double* db,
    int N,
    int C_in,
    int H,
    int W_in,
    int C_out,
    int kH,
    int kW,
    int stride,
    int pad,
    int H_out,
    int W_out
) {
    const size_t out_plane = (size_t)H_out * (size_t)W_out;
    const size_t in_plane = (size_t)H * (size_t)W_in;
    const size_t w_size = (size_t)C_out * (size_t)C_in * (size_t)kH * (size_t)kW;

    memset(dX, 0, (size_t)N * (size_t)C_in * in_plane * sizeof(double));
    memset(dW, 0, w_size * sizeof(double));
    if (db) {
        memset(db, 0, (size_t)C_out * sizeof(double));
    }

    for (int n = 0; n < N; ++n) {
        const double* x_n = X + (size_t)n * (size_t)C_in * in_plane;
        double* dx_n = dX + (size_t)n * (size_t)C_in * in_plane;
        const double* dy_n = dY + (size_t)n * (size_t)C_out * out_plane;

        for (int co = 0; co < C_out; ++co) {
            const double* dy_nco = dy_n + (size_t)co * out_plane;
            if (db) {
                double b_acc = 0.0;
                for (size_t idx = 0; idx < out_plane; ++idx) b_acc += dy_nco[idx];
                db[co] += b_acc;
            }
            const double* w_co = W + (size_t)co * (size_t)C_in * (size_t)kH * (size_t)kW;
            double* dw_co = dW + (size_t)co * (size_t)C_in * (size_t)kH * (size_t)kW;
            for (int ci = 0; ci < C_in; ++ci) {
                const double* x_nci = x_n + (size_t)ci * in_plane;
                double* dx_nci = dx_n + (size_t)ci * in_plane;
                const double* w_coci = w_co + (size_t)ci * (size_t)kH * (size_t)kW;
                double* dw_coci = dw_co + (size_t)ci * (size_t)kH * (size_t)kW;
                for (int kh = 0; kh < kH; ++kh) {
                    const int oh_start = max_int(0, ceil_div_pos(pad - kh, stride));
                    const int oh_end = min_int(H_out, ceil_div_pos(H + pad - kh, stride));
                    if (oh_start >= oh_end) continue;
                    for (int kw = 0; kw < kW; ++kw) {
                        const double w_val = w_coci[(size_t)kh * (size_t)kW + (size_t)kw];
                        double dw_acc = 0.0;
                        const int ow_start = max_int(0, ceil_div_pos(pad - kw, stride));
                        const int ow_end = min_int(W_out, ceil_div_pos(W_in + pad - kw, stride));
                        if (ow_start >= ow_end) continue;
                        for (int oh = oh_start; oh < oh_end; ++oh) {
                            const int ih = oh * stride - pad + kh;
                            const double* x_row = x_nci + (size_t)ih * (size_t)W_in;
                            double* dx_row = dx_nci + (size_t)ih * (size_t)W_in;
                            const double* dy_row = dy_nco + (size_t)oh * (size_t)W_out;
                            for (int ow = ow_start; ow < ow_end; ++ow) {
                                const int iw = ow * stride - pad + kw;
                                const double dy_v = dy_row[ow];
                                dw_acc += dy_v * x_row[iw];
                                dx_row[iw] += w_val * dy_v;
                            }
                        }
                        dw_coci[(size_t)kh * (size_t)kW + (size_t)kw] += dw_acc;
                    }
                }
            }
        }
    }
}
