// 由 tools/rtl/gen_consts.py 生成（sru.core.fill._bw_exceed_threshold），不要手改
// 位宽阈值：max_abs_rel >= bw_thresh(ku, kv) 等价于 patch.required_bits(max_abs_rel, ku, kv, "bezier") > 48。
// ku、kv = 1..4（金模型 KC = 4）；default 返回全 1（任何输入都判超）
function automatic logic [47:0] bw_thresh(
    input logic [2:0] ku,
    input logic [2:0] kv
);
    case ({ku, kv})
        6'd9: bw_thresh = 48'd271484353;
        6'd10: bw_thresh = 48'd35721626;
        6'd11: bw_thresh = 48'd3171547;
        6'd12: bw_thresh = 48'd340036;
        6'd17: bw_thresh = 48'd35721626;
        6'd18: bw_thresh = 48'd4700214;
        6'd19: bw_thresh = 48'd417309;
        6'd20: bw_thresh = 48'd44742;
        6'd25: bw_thresh = 48'd3171547;
        6'd26: bw_thresh = 48'd417309;
        6'd27: bw_thresh = 48'd37051;
        6'd28: bw_thresh = 48'd3973;
        6'd33: bw_thresh = 48'd340036;
        6'd34: bw_thresh = 48'd44742;
        6'd35: bw_thresh = 48'd3973;
        6'd36: bw_thresh = 48'd426;
        default: bw_thresh = 48'hFFFFFFFFFFFF;
    endcase
endfunction
