`default_nettype none
// 延迟着色电路：64 位 G-buffer 字 -> 8 位 RGB（固定功能 MToon，颜色模式、无阴影、无描边）。
// 逐位对齐金模型 `sru/shading/shade.py::_shade_core`（`shadow=None`、`outline=False`、
// `color_bound=True`、`unlit_eyes` 由端口给）。
//
// ## 每个像素的运算（与 _shade_core 逐式相同，右移都是算术右移 = 向下取整）
//
//   depth_q12 = depth16 << 4
//   rgb565 = word[15:0] -> r8/g8/b8 -> 查 sRGB->线性表得 albedo（Q16，逐通道）
//   tx/ty = word 的八面体 9 位（>=256 减 512）；oct_decode 得 n9（x,y,z），
//   n9.z < 0 时三个分量整体取反；再归一化成 n_q14（Q1.14，见 _normalize_comp）
//   mat = patch_material[patch_id]（表尾由主机按金模型的 clip 展开），未覆盖时取 0
//   三盏方向光：dot_q16 = (n·l) >> 12
//               sh = clip(((dot_q16 - a_q16) * inv) >> 24, 0, 256)
//               k  = shade_mul + (((256 - shade_mul) * sh) >> 8)
//               direct += (k * weight) >> 8
//   半球光：t = clip(128 + ((n·hemi_dir) >> 12) >> 9, 0, 256)
//           hemi = ground + (((sky - ground) * t) >> 8)
//   total = direct + hemi；lit = (albedo * total) >> 12
//   lin = unlit ? albedo : lit；lin += emissive << 4
//   边缘光：pos = (dx, dy, -depth_q12) >>> 16 的 x/y 分量，dx = (2px+1-w)*depth_q12、
//           dy = -(2py+1-h)*depth_q12 (Q16)；v_q14 = 归一化(-pos)
//           dotnv = (n·v) >> 20；tt = clip(256 - dotnv + lift, 0, 256)
//           tpow = tt，7 级条件乘 tpow = (p > k) ? ((tpow*tt)>>8) : tpow
//           rim_lin = ((rim_color * tpow) >> 8) << 4
//           rim_mix = 256 + ((rim_mix_q8 * (total - 4096)) >> 12)
//           lin += rim_on ? ((rim_lin * rim_mix) >> 8) : 0
//   线性->sRGB：i = clip(lin,0,65535) >> 8，f = clip(lin,0,65535) & 255
//               out = (lut[i]*(256-f) + lut[i+1]*f + 128) >> 8
//   未覆盖像素输出背景灰。
//
// 归一化用的就是 `_normalize_comp`：先把三分量左移 8 位，再
//   mag2 = |c|^2；(y,s) = rsqrt_unit(mag2)；num = c*y；
//   out = (num + sign(num)*2^(s-15)) >>> (s-14)。
// 左移 8 位会改变舍入位置，不能省。`_normalize_comp` 在 mag2 = 0 时输出 (0,0,0)，
// 而 sru_normalize_core 的退化输出是 (0,0,16384)，所以输出级用 tag 里的 deg 位改写成 0。
// 法线 mag2 恒 > 0（八面体解码得不到零向量）；视线在 depth16 = 0 时会。
//
// ## 输入契约（主机保证；越界不在本模块定义范围内）
//
// - s_px < cfg_w <= 1024、s_py < cfg_h <= 1024；s_word 是 G-buffer v0 0.2.0 的字。
// - 方向光 / 半球光方向：Q1.14，各分量 |x| <= 16384（单位向量四舍五入）。
// - 灯光权重 / 天空色 / 地面色：Q12，0..2^20（与 viewer_lights 的 clip 一致）。
// - cfg_inv2f = round(2^16/(2*focal)) <= 256（focal >= 128；800x600 正式机位是 24/29）。
//   这是金模型 int64 不溢出的前提：视线 c8 = (-pos)<<8，mag2 <= 3*|c8|^2 要 < 2^63，
//   即 |pos| < 6.85e6；本模块按 |pos| <= 2^22（cfg_inv2f <= 256）定宽。
//   inv2f 更大时金模型自己会 int64 回绕，本模块不负责那种输入。
// - 材质表每行由 `shade.runtime_params` 产生（toony 夹到 0.999 -> inv <= 32785934 < 2^25，
//   a_q16 ∈ [-131072, 65470]）；面片表的值 < 材质表行数（NMAT = 64）。
//
// ## 位宽（按输入契约推出的理论范围，不是实测范围；实测见文末）
//
//   depth_q12            0 .. 1048560                       20 位无符号
//   n9 分量              -255 .. 257                        11 位有符号（含中间量）
//   c_n = n9 << 8        -65280 .. 65792                    18 位有符号
//   c_v = (-pos) << 8    -2^30 .. 2^30                      32 位有符号
//   n_q14 / v_q14        -16385 .. 16385                    16 位有符号
//   (n·l) 三项和          |.| <= 3*16385*16384 = 805355520   30 位有符号（32 位够）
//   dot_q16              |.| <= 196620                      19 位有符号
//   a_q16                -131072 .. 65470                   18 位有符号
//   inv                  32768 .. 32785934                  25 位无符号
//   (dot-a)*inv          |.| <= 1.08e13                     45 位有符号
//   sh                   0 .. 256                           9 位无符号
//   k                    0 .. 256                           9 位无符号
//   k*weight             0 .. 2^28                          30 位无符号
//   direct               0 .. 3*2^20 = 3145728              22 位无符号
//   hemi_dot             |.| <= 196620                      19 位有符号
//   hemi                 -2^20 .. 2^21                      23 位有符号
//   total                -2^20 .. 5*2^20                    24 位有符号
//   albedo*total         |.| <= 3.44e11                     40 位有符号
//   lit（>>12 后）        -2^20 .. 8.39e7                    28 位有符号
//   emissive << 4        0 .. 65536                         17 位无符号
//   lin（加 rim 前）      -2^20 .. 8.4e7                     29 位有符号
//   dotnv                |.| <= 768                         11 位有符号
//   tt（夹取前）          -512 .. 1536                       12 位有符号
//   tpow                 0 .. 256                           9 位无符号
//   rim_color*tpow       0 .. 2^20                          21 位无符号
//   rim_mix              -65536 .. 327680                   20 位有符号
//   rim_lin*rim_mix      |.| <= 2.15e10                     37 位有符号
//   lin（加 rim 后）      |.| <= 1.68e8                      29 位有符号
//   a*(256-f)+b*f+128    0 .. 130433                        18 位无符号
//
// `lin` 的理论下界是 0：灯光权重、albedo、emissive、rim 都非负，rim_mix 最小为 0。
// 所以线性->sRGB 的「下界 0」夹取不可达，只有上界 65535 可达。实测三机位 lin 0..123182。
//
// ## 乘法（操作数都不超过 27 位，乘法后至少一级寄存器）
//
//   2  12x20  屏幕坐标 x 深度（dx / dy）
//   4  16x16  dx 的高/低半 x inv2f（两个坐标轴各两个）
//   15 16x16  三盏方向光 + 半球光 + 视线共 5 组三分量点积
//   3  20x25  shading 的 (dot_q16 - a_q16) x inv
//   9  9x9    (256 - shade_mul) x sh（3 盏灯 x 3 通道）
//   9  9x21   k x weight（3 盏灯 x 3 通道）
//   3  22x9   (sky - ground) x t
//   7  9x9    边缘光幂次的 7 级条件乘（每级一个）
//   3  16x24  albedo x total
//   3  13x9   rim_color x tpow
//   3  10x24  rim_mix_q8 x (total - 4096)，逐通道
//   3  17x20  rim_lin x rim_mix
//   6  8x9    线性->sRGB 插值（3 通道 x 2 项）
//   共 70 个。两个 sru_normalize_core 另有 21 个/个（9 个 16x16 平方、3 个 32x20 num、
//   rsqrt 里 9 个），共 42 个。
//
// ## 流水线（II = 1，全局使能 en = !m_valid || m_ready，s_ready = en）
//
//   输入组合：G-buffer 解包、八面体解码与翻转、RGB565 展开、屏幕坐标项
//   S1  dx/dy = 屏幕坐标 x depth_q12；面片表、sRGB->线性表的读地址
//   S2  面片表数据 -> 材质表读地址；dx/dy 的高/低半 x inv2f
//   S3  pos、c_v、材质行；两个归一化单元开始
//   S18 归一化输出（28 级）+ 零向量改写（1 级）
//   L1  5 组点积          L2  右移得 dot_q16 / dotnv
//   L3  (dot-a)*inv、tt、半球 t
//   L4  sh、{(256-sm)*sh}、{(sky-ground)*t}、tt*tt
//   L5  k、hemi、tpow2    L6  k*weight、tpow3
//   L7  direct、tpow4     L8  total、tpow5
//   L9  albedo*total、rim_mix 乘积、tpow6
//   L10 lit/lin、rim_mix、tpow7   L11 tpow8   L12 rim_color*tpow8
//   L13 rim_lin*rim_mix    L14 lin + rim
//   L15 夹取与线性->sRGB 表读地址   L16 插值   L17 未覆盖像素换背景灰、输出寄存器
//   输入被接收后 36 拍出结果。
//
// ## 存储器（全部同步读、单写口、没有初值；主机在复位之后、送像素之前写满）
//
//   面片 -> 材质     16384 x 8
//   材质参数表       64 x 256（布局见 MAT_*_LSB）
//   sRGB -> 线性     3 份 256 x 16（三个通道同拍各读一次，共享写口）
//   线性 -> sRGB     6 份 257 x 8（每个通道读 i 与 i+1 各一份，共享写口）
//   rsqrt 表         2 份 256 x 20（两个 sru_normalize_core 各一份，共享写口）
//
// 实测中间量范围（2026-11-20，tmp/m41_shade.sru 三个机位全帧，见
// tmp/shade_ranges/ranges.py；只用来确认没有越出上面的理论界，不用于定宽）：
//   dx -111094560..111103152、dy -122761456..121774304、pos -261248..53885、
//   dot_q16 -65540..65539、hemi_dot -65540..65536、total 2994..7733、
//   lit 0..123182、dotnv -95..256、rim 各项 0（资产没有边缘光材质）。
//
// 同步高有效复位；只复位 valid，数据寄存器不复位；没有上电初值。

module sru_shade (
    input  wire logic          clk,
    input  wire logic          rst,

    // ---- 面片号 -> 材质号（16384 项，8 位）----
    input  wire logic          pm_we,
    input  wire logic [13:0]   pm_addr,
    input  wire logic [7:0]    pm_wdata,

    // ---- 材质参数表（NMAT 行，每行 256 位，布局见 MAT_*_LSB）----
    input  wire logic          mat_we,
    input  wire logic [5:0]    mat_addr,
    input  wire logic [255:0]  mat_wdata,

    // ---- sRGB -> 线性 Q16（256 x 16）----
    input  wire logic          s2l_we,
    input  wire logic [7:0]    s2l_addr,
    input  wire logic [15:0]   s2l_wdata,

    // ---- 线性 Q16 -> sRGB 8 位（257 x 8）----
    input  wire logic          l2s_we,
    input  wire logic [8:0]    l2s_addr,
    input  wire logic [7:0]    l2s_wdata,

    // ---- rsqrt 查找表（256 x 20，直通给两个归一化单元）----
    input  wire logic          rsq_we,
    input  wire logic [7:0]    rsq_addr,
    input  wire logic [19:0]   rsq_wdata,

    // ---- 帧配置（一帧内不变）----
    // {l2{z,y,x}, l1{z,y,x}, l0{z,y,x}}，各 16 位有符号 Q1.14
    input  wire logic [143:0]  cfg_light_dir,
    // {l2{b,g,r}, l1{b,g,r}, l0{b,g,r}}，各 21 位无符号 Q12（线性色 x 强度 / pi）
    input  wire logic [188:0]  cfg_light_w,
    // 半球光方向 {z,y,x}，各 16 位有符号 Q1.14
    input  wire logic [47:0]   cfg_hemi_dir,
    // 天空色 / 地面色 {b,g,r}，各 21 位无符号 Q12
    input  wire logic [62:0]   cfg_hemi_sky,
    input  wire logic [62:0]   cfg_hemi_ground,
    input  wire logic [15:0]   cfg_inv2f,       // round(2^16 / (2*focal))，契约 <= 256
    input  wire logic [9:0]    cfg_w,
    input  wire logic [9:0]    cfg_h,
    input  wire logic [7:0]    cfg_bg,
    input  wire logic          cfg_unlit_eyes,

    // ---- 像素流 ----
    input  wire logic          s_valid,
    output logic               s_ready,
    input  wire logic          s_covered,
    input  wire logic [63:0]   s_word,
    input  wire logic [9:0]    s_px,
    input  wire logic [9:0]    s_py,
    input  wire logic          s_last,

    output logic               m_valid,
    input  wire logic          m_ready,
    output logic [23:0]        m_rgb,          // {R, G, B}
    output logic               m_last
);

    localparam int NPM  = 16384;
    localparam int NMAT = 64;

    // 材质表行（256 位）的字段位置，LSB 起。未用的字段照样从写口写入、读回时不使用。
    localparam int MAT_FLAGS_LSB      = 0;      // 6   flags
    localparam int MAT_CLASS_LSB      = 6;      // 3   class_id
    localparam int MAT_ALPHA_MODE_LSB = 9;      // 2   本模块不用
    localparam int MAT_ALPHA_CUT_LSB  = 11;     // 9   不用
    localparam int MAT_SHADOW_A_LSB   = 20;     // 8   不用
    localparam int MAT_SMUL_R_LSB     = 28;     // 9
    localparam int MAT_SMUL_G_LSB     = 37;     // 9
    localparam int MAT_SMUL_B_LSB     = 46;     // 9
    localparam int MAT_A_LSB          = 55;     // 18 有符号
    localparam int MAT_INV_LSB        = 73;     // 25
    localparam int MAT_RIM_R_LSB      = 98;     // 13
    localparam int MAT_RIM_G_LSB      = 111;    // 13
    localparam int MAT_RIM_B_LSB      = 124;    // 13
    localparam int MAT_RIM_POW_LSB    = 137;    // 4
    localparam int MAT_RIM_LIFT_LSB   = 141;    // 10
    localparam int MAT_RIM_MIX_LSB    = 151;    // 9
    localparam int MAT_OL_R_LSB       = 160;    // 13  不用
    localparam int MAT_OL_G_LSB       = 173;    // 13  不用
    localparam int MAT_OL_B_LSB       = 186;    // 13  不用
    localparam int MAT_OL_MIX_LSB     = 199;    // 9   不用
    localparam int MAT_EMIS_R_LSB     = 208;    // 13
    localparam int MAT_EMIS_G_LSB     = 221;    // 13
    localparam int MAT_EMIS_B_LSB     = 234;    // 13

    // 穿过流水线的随像素数据。放在归一化单元的 tag 里带过 28 级，保证与法线/视线对齐。
    typedef struct packed {
        logic               last;
        logic               deg_n;      // 法线归一化 mag2 == 0（输出改写成 0）
        logic [47:0]        alb;        // {b,g,r} Q16
        logic [38:0]        emis;       // {b,g,r} Q12
        logic [8:0]         rim_mix_q;  // Q8
        logic [9:0]         rim_lift;   // Q8
        logic [3:0]         rim_power;
        logic [38:0]        rim_col;    // {b,g,r} Q12
        logic [24:0]        inv;
        logic signed [17:0] a_q16;
        logic [26:0]        smul;       // {b,g,r} Q8
        logic               rim_on;
        logic               unlit;
        logic               covered;
    } tag_t;                            // 224 位

    // 边缘光 / 收尾阶段随像素的慢变量。
    typedef struct packed {
        logic        last;
        logic        covered;
        logic        rim_on;
        logic [3:0]  rim_power;
        logic [38:0] rim_col;
    } side_t;                           // 46 位


    // ---- 全局使能 ----
    wire logic en;
    assign en      = !m_valid || m_ready;
    assign s_ready = en;

    // ---------------- 存储器 ----------------
    logic [7:0]   pm_mem  [0:NPM-1];
    logic [255:0] mat_mem [0:NMAT-1];
    logic [15:0]  s2l_bank [0:2][0:255];
    logic [7:0]   l2s_a [0:2][0:256];
    logic [7:0]   l2s_b [0:2][0:256];

    always_ff @(posedge clk) begin
        if (pm_we) begin
            pm_mem[pm_addr] <= pm_wdata;
        end
    end

    always_ff @(posedge clk) begin
        if (mat_we) begin
            mat_mem[mat_addr] <= mat_wdata;
        end
    end

    always_ff @(posedge clk) begin
        if (s2l_we) begin
            s2l_bank[0][s2l_addr] <= s2l_wdata;
            s2l_bank[1][s2l_addr] <= s2l_wdata;
            s2l_bank[2][s2l_addr] <= s2l_wdata;
        end
    end

    always_ff @(posedge clk) begin
        if (l2s_we) begin
            for (int c = 0; c < 3; c++) begin
                l2s_a[c][l2s_addr] <= l2s_wdata;
                l2s_b[c][l2s_addr] <= l2s_wdata;
            end
        end
    end

    // ---------------- 帧配置解包 ----------------
    logic signed [15:0] ld [0:2][0:2];      // [灯][轴向] Q1.14
    logic [20:0]        lw [0:2][0:2];      // [灯][通道] Q12
    logic signed [15:0] hdx, hdy, hdz;
    logic [20:0]        sky [0:2];
    logic [20:0]        gnd [0:2];

    always_comb begin
        for (int i = 0; i < 3; i++) begin
            for (int a = 0; a < 3; a++) begin
                ld[i][a] = $signed(cfg_light_dir[i*48 + a*16 +: 16]);
                lw[i][a] = cfg_light_w[i*63 + a*21 +: 21];
            end
        end
        hdx = $signed(cfg_hemi_dir[0 +: 16]);
        hdy = $signed(cfg_hemi_dir[16 +: 16]);
        hdz = $signed(cfg_hemi_dir[32 +: 16]);
        for (int c = 0; c < 3; c++) begin
            sky[c] = cfg_hemi_sky[c*21 +: 21];
            gnd[c] = cfg_hemi_ground[c*21 +: 21];
        end
    end

    // 半球光的 sky - ground 只取决于帧配置，提前一拍算好存寄存器（每拍刷新，配置在
    // 帧开始前写好、帧内不变，所以与原来逐位相同）。原来减法与乘法在同一拍，
    // 2 路 sru_core 布局里 cfg_hemi_* → 加法 → DSP 是 −0.456 ns（docs/board.md 3.9 节）。
    logic signed [21:0] sg_diff [0:2];
    always_ff @(posedge clk) begin
        for (int c = 0; c < 3; c++) begin
            sg_diff[c] <= $signed({1'b0, sky[c]}) + (-$signed({1'b0, gnd[c]}));
        end
    end

    // ---------------- 输入组合：G-buffer 解包 ----------------
    wire logic [15:0] w_depth16 = s_word[63:48];
    wire logic [13:0] w_patch   = s_word[29:16];
    wire logic [17:0] w_nfield  = s_word[47:30];
    wire logic [15:0] w_rgb565  = s_word[15:0];
    wire logic [8:0]  w_tx9     = w_nfield[8:0];
    wire logic [8:0]  w_ty9     = w_nfield[17:9];

    wire logic signed [9:0] w_tx = (w_tx9 >= 9'd256)
                                 ? ($signed({1'b0, w_tx9}) - 10'sd512)
                                 : $signed({1'b0, w_tx9});
    wire logic signed [9:0] w_ty = (w_ty9 >= 9'd256)
                                 ? ($signed({1'b0, w_ty9}) - 10'sd512)
                                 : $signed({1'b0, w_ty9});

    wire logic [9:0] w_ax = w_tx[9] ? (10'(~w_tx) + 10'd1) : 10'(w_tx);
    wire logic [9:0] w_ay = w_ty[9] ? (10'(~w_ty) + 10'd1) : 10'(w_ty);
    wire logic signed [10:0] w_z = 11'sd255 - $signed({1'b0, w_ax})
                                            - $signed({1'b0, w_ay});   // -257..255
    wire logic w_fold = w_z[10];                                        // z < 0

    // 折叠：x' = sign(x)*(255-|y|)、y' = sign(y)*(255-|x|)，z 不变
    wire logic signed [10:0] w_xa = 11'sd255 - $signed({1'b0, w_ay});
    wire logic signed [10:0] w_ya = 11'sd255 - $signed({1'b0, w_ax});
    wire logic signed [10:0] w_x1 = w_fold ? (w_tx[9] ? -w_xa : w_xa)
                                          : $signed(w_tx);
    wire logic signed [10:0] w_y1 = w_fold ? (w_ty[9] ? -w_ya : w_ya)
                                          : $signed(w_ty);
    // 双面材质：n_z < 0 时整体取反（与金模型 normal *= faceDirection 同义）
    wire logic signed [10:0] w_nx = w_fold ? -w_x1 : w_x1;
    wire logic signed [10:0] w_ny = w_fold ? -w_y1 : w_y1;
    wire logic signed [10:0] w_nz = w_fold ? -w_z  : w_z;

    // c_n = n9 << 8（18 位有符号）
    wire logic signed [17:0] w_cnx = {{7{w_nx[10]}}, w_nx} << 8;
    wire logic signed [17:0] w_cny = {{7{w_ny[10]}}, w_ny} << 8;
    wire logic signed [17:0] w_cnz = {{7{w_nz[10]}}, w_nz} << 8;

    // RGB565 -> 8 位（(r5<<3)|(r5>>2) 等）
    wire logic [4:0] w_r5 = w_rgb565[15:11];
    wire logic [5:0] w_g6 = w_rgb565[10:5];
    wire logic [4:0] w_b5 = w_rgb565[4:0];
    wire logic [7:0] w_r8 = {w_r5, w_r5[4:2]};
    wire logic [7:0] w_g8 = {w_g6, w_g6[5:4]};
    wire logic [7:0] w_b8 = {w_b5, w_b5[4:2]};

    // 屏幕坐标项：sx = 2*px + 1 - w，sy = 2*py + 1 - h
    wire logic [11:0] w_sx_p = {1'b0, s_px, 1'b0} + 12'd1;
    wire logic [11:0] w_sy_p = {1'b0, s_py, 1'b0} + 12'd1;
    wire logic signed [11:0] w_sx = $signed(w_sx_p) - $signed({2'b0, cfg_w});
    wire logic signed [11:0] w_sy = $signed(w_sy_p) - $signed({2'b0, cfg_h});
    wire logic [19:0] w_depth12 = {w_depth16, 4'b0};

    // ---------------- S1 ----------------
    logic               v1;
    logic [13:0]        pat1;
    logic [7:0]         r1, g1, b1;
    logic signed [17:0] cn1x, cn1y, cn1z;
    logic signed [31:0] dx1, dy1;
    logic [19:0]        dep1;
    logic               cov1, last1;

    always_ff @(posedge clk) begin
        if (rst) begin
            v1 <= 1'b0;
        end else if (en) begin
            v1    <= s_valid;
            pat1  <= w_patch;
            r1    <= w_r8;
            g1    <= w_g8;
            b1    <= w_b8;
            cn1x  <= w_cnx;
            cn1y  <= w_cny;
            cn1z  <= w_cnz;
            dx1   <= w_sx * $signed({1'b0, w_depth12});   // 12x20，值 < 2^31
            dy1   <= -(w_sy * $signed({1'b0, w_depth12}));
            dep1  <= w_depth12;
            cov1  <= s_covered;
            last1 <= s_last;
        end
    end

    // ---- S1 的存储器读：面片表、sRGB->线性（三个通道各一份存储）----
    logic [7:0]  pm_q;
    logic [15:0] s2l_q [0:2];

    always_ff @(posedge clk) begin
        if (en) begin
            pm_q     <= pm_mem[pat1];
            s2l_q[0] <= s2l_bank[0][r1];
            s2l_q[1] <= s2l_bank[1][g1];
            s2l_q[2] <= s2l_bank[2][b1];
        end
    end

    // ---------------- S2：dx/dy x inv2f ----------------
    logic               v2;
    logic signed [17:0] cn2x, cn2y, cn2z;
    logic signed [47:0] ppx2, ppy2;
    logic [19:0]        dep2;
    logic               cov2, last2;

    // dx = hi*2^16 + lo（算术右移 + 低 16 位），两个 16x16 乘法拼回精确乘积
    wire logic signed [15:0] w_dxhi = dx1 >>> 16;
    wire logic        [15:0] w_dxlo = dx1[15:0];
    wire logic signed [15:0] w_dyhi = dy1 >>> 16;
    wire logic        [15:0] w_dylo = dy1[15:0];
    wire logic signed [31:0] w_phx = w_dxhi * $signed({1'b0, cfg_inv2f});
    wire logic        [31:0] w_plx = w_dxlo * cfg_inv2f;
    wire logic signed [31:0] w_phy = w_dyhi * $signed({1'b0, cfg_inv2f});
    wire logic        [31:0] w_ply = w_dylo * cfg_inv2f;
    wire logic signed [47:0] w_ppx = (48'(w_phx) <<< 16) + 48'(w_plx);
    wire logic signed [47:0] w_ppy = (48'(w_phy) <<< 16) + 48'(w_ply);

    always_ff @(posedge clk) begin
        if (rst) begin
            v2 <= 1'b0;
        end else if (en) begin
            v2      <= v1;
            cn2x    <= cn1x;
            cn2y    <= cn1y;
            cn2z    <= cn1z;
            ppx2    <= w_ppx;
            ppy2    <= w_ppy;
            dep2    <= dep1;
            cov2    <= cov1;
            last2   <= last1;
        end
    end

    // ---- S2 的存储器读：材质参数行（地址是 S2 上面这级的 pm_q，数据在 S3 有效）----
    logic [255:0] mat_q;

    always_ff @(posedge clk) begin
        if (en) begin
            mat_q <= mat_mem[pm_q[5:0]];
        end
    end

    // ---------------- S3：视线向量、材质行；送进两个归一化单元 ----------------
    logic               v3;
    logic               cov3, last3;
    logic signed [17:0] cn3x, cn3y, cn3z;
    logic signed [31:0] cv3x, cv3y, cv3z;
    logic               degv3;
    logic [15:0]        alb3 [0:2];

    // pos = p >>> 16（算术右移 = 向下取整），视线 = -pos
    wire logic signed [31:0] w_posx = ppx2 >>> 16;
    wire logic signed [31:0] w_posy = ppy2 >>> 16;
    wire logic signed [31:0] w_cvx = (-w_posx) << 8;
    wire logic signed [31:0] w_cvy = (-w_posy) << 8;
    wire logic signed [31:0] w_cvz = 32'(dep2) << 8;
    wire logic w_degv = (w_cvx == 32'sd0) && (w_cvy == 32'sd0) && (w_cvz == 32'sd0);

    always_ff @(posedge clk) begin
        if (rst) begin
            v3 <= 1'b0;
        end else if (en) begin
            v3      <= v2;
            cov3    <= cov2;
            last3   <= last2;
            cn3x    <= cn2x;
            cn3y    <= cn2y;
            cn3z    <= cn2z;
            cv3x    <= w_cvx;
            cv3y    <= w_cvy;
            cv3z    <= w_cvz;
            degv3   <= w_degv;
            alb3[0] <= s2l_q[0];
            alb3[1] <= s2l_q[1];
            alb3[2] <= s2l_q[2];
        end
    end

    // 材质行解包（S3 的组合逻辑：mat_q 是本拍的存储器输出，进 tag）
    wire logic [5:0]         m_flags = mat_q[MAT_FLAGS_LSB +: 6];
    wire logic [2:0]         m_class = mat_q[MAT_CLASS_LSB +: 3];
    wire logic signed [17:0] m_a     = $signed(mat_q[MAT_A_LSB +: 18]);
    wire logic [24:0]        m_inv   = mat_q[MAT_INV_LSB +: 25];
    wire logic [3:0]         m_rpow  = mat_q[MAT_RIM_POW_LSB +: 4];
    wire logic [9:0]         m_rlift = mat_q[MAT_RIM_LIFT_LSB +: 10];
    wire logic [8:0]         m_rmix  = mat_q[MAT_RIM_MIX_LSB +: 9];
    wire logic [38:0]        m_smul  = {mat_q[MAT_SMUL_B_LSB +: 9],
                                        mat_q[MAT_SMUL_G_LSB +: 9],
                                        mat_q[MAT_SMUL_R_LSB +: 9]};
    wire logic [38:0]        m_rimc  = {mat_q[MAT_RIM_B_LSB +: 13],
                                        mat_q[MAT_RIM_G_LSB +: 13],
                                        mat_q[MAT_RIM_R_LSB +: 13]};
    wire logic [38:0]        m_emis  = {mat_q[MAT_EMIS_B_LSB +: 13],
                                        mat_q[MAT_EMIS_G_LSB +: 13],
                                        mat_q[MAT_EMIS_R_LSB +: 13]};
    wire logic [47:0]        m_alb   = {alb3[2], alb3[1], alb3[0]};

    // 未覆盖像素的材质号按金模型取 0（`mat = where(covered, mat, 0)`）
    wire logic [47:0]  w_alb_s  = cov3 ? m_alb  : 48'd0;
    wire logic [38:0]  w_emis_s = cov3 ? m_emis : 39'd0;
    wire logic [38:0]  w_smul_s = cov3 ? m_smul : 39'd0;
    wire logic [38:0]  w_rimc_s = cov3 ? m_rimc : 39'd0;

    wire logic w_unlit  = ((m_flags & 6'b000001) != 6'd0)
                        && (cfg_unlit_eyes || (m_class != 3'd2));
    wire logic w_rim_on = (m_flags & 6'b000010) != 6'd0;

    tag_t tag3;
    always_comb begin
        tag3.last      = last3;
        tag3.deg_n     = 1'b0;      // 八面体解码不可能得到零向量（见文件头）
        tag3.alb       = w_alb_s;
        tag3.emis      = w_emis_s;
        tag3.rim_mix_q = m_rmix;
        tag3.rim_lift  = m_rlift;
        tag3.rim_power = m_rpow;
        tag3.rim_col   = w_rimc_s;
        tag3.inv       = m_inv;
        tag3.a_q16     = m_a;
        tag3.smul      = w_smul_s;
        tag3.rim_on    = w_rim_on;
        tag3.unlit     = w_unlit;
        tag3.covered   = cov3;
    end

    // ---------------- 两个归一化单元（28 级）----------------
    // s_c 的 32 位分量要符号扩展（18 位的 c_n）。
    // s_valid 与 en 相与：en = 0 时单元内部的输出级可能是空的，它自己的 en 会推进；
    // 不再送新数据，否则同一像素会被收两次（随机反压下实测到过重复输出）。
    wire logic signed [31:0] w_cn3x32 = {{14{cn3x[17]}}, cn3x};
    wire logic signed [31:0] w_cn3y32 = {{14{cn3y[17]}}, cn3y};
    wire logic signed [31:0] w_cn3z32 = {{14{cn3z[17]}}, cn3z};

    logic             na_valid, nb_valid;
    tag_t             na_tag_in, na_tag_out;
    logic             nb_tag_in, nb_tag_out;
    logic [47:0]      na_n, nb_n;

    sru_normalize_core #(.TW(224), .CW(32)) u_norm_a (
        .clk       (clk),
        .rst       (rst),
        .lut_we    (rsq_we),
        .lut_addr  (rsq_addr),
        .lut_wdata (rsq_wdata),
        .s_valid   (v3 && en),
        .s_ready   (),
        .s_tag     (na_tag_in),
        .s_c       ({w_cn3z32, w_cn3y32, w_cn3x32}),
        .m_valid   (na_valid),
        .m_ready   (en),
        .m_tag     (na_tag_out),
        .m_n       (na_n)
    );

    sru_normalize_core #(.TW(1), .CW(32)) u_norm_b (
        .clk       (clk),
        .rst       (rst),
        .lut_we    (rsq_we),
        .lut_addr  (rsq_addr),
        .lut_wdata (rsq_wdata),
        .s_valid   (v3 && en),
        .s_ready   (),
        .s_tag     (nb_tag_in),
        .s_c       ({cv3z, cv3y, cv3x}),
        .m_valid   (nb_valid),
        .m_ready   (en),
        .m_tag     (nb_tag_out),
        .m_n       (nb_n)
    );

    assign na_tag_in = tag3;
    assign nb_tag_in = degv3;

    // ---------------- S18：归一化输出、零向量改写 ----------------
    logic               v4;
    tag_t               tag4;
    logic signed [15:0] n4x, n4y, n4z;
    logic signed [15:0] vv4x, vv4y, vv4z;

    always_ff @(posedge clk) begin
        if (rst) begin
            v4 <= 1'b0;
        end else if (en) begin
            v4   <= na_valid && nb_valid;
            tag4 <= na_tag_out;
            n4x  <= na_tag_out.deg_n ? 16'sd0 : $signed(na_n[0  +: 16]);
            n4y  <= na_tag_out.deg_n ? 16'sd0 : $signed(na_n[16 +: 16]);
            n4z  <= na_tag_out.deg_n ? 16'sd0 : $signed(na_n[32 +: 16]);
            vv4x <= nb_tag_out       ? 16'sd0 : $signed(nb_n[0  +: 16]);
            vv4y <= nb_tag_out       ? 16'sd0 : $signed(nb_n[16 +: 16]);
            vv4z <= nb_tag_out       ? 16'sd0 : $signed(nb_n[32 +: 16]);
        end
    end

    // ---------------- L1：点积 ----------------
    logic signed [31:0] nl5 [0:2];
    logic signed [31:0] nh5;
    logic signed [31:0] nv5;

    always_comb begin
        for (int i = 0; i < 3; i++) begin
            nl5[i] = n4x * ld[i][0] + n4y * ld[i][1] + n4z * ld[i][2];
        end
        nh5 = n4x * hdx + n4y * hdy + n4z * hdz;
        nv5 = n4x * vv4x + n4y * vv4y + n4z * vv4z;
    end

    logic               v5r;
    tag_t               tag5r;
    logic signed [31:0] nl5r [0:2];
    logic signed [31:0] nh5r;
    logic signed [31:0] nv5r;

    always_ff @(posedge clk) begin
        if (rst) begin
            v5r <= 1'b0;
        end else if (en) begin
            v5r     <= v4;
            tag5r   <= tag4;
            nl5r[0] <= nl5[0];
            nl5r[1] <= nl5[1];
            nl5r[2] <= nl5[2];
            nh5r    <= nh5;
            nv5r    <= nv5;
        end
    end

    // ---------------- L2：右移 ----------------
    logic               v6;
    tag_t               tag6;
    logic signed [18:0] dot6 [0:2];
    logic signed [18:0] hd6;
    logic signed [10:0] dnv6;

    always_ff @(posedge clk) begin
        if (rst) begin
            v6 <= 1'b0;
        end else if (en) begin
            v6       <= v5r;
            tag6     <= tag5r;
            dot6[0]  <= 19'(nl5r[0] >>> 12);
            dot6[1]  <= 19'(nl5r[1] >>> 12);
            dot6[2]  <= 19'(nl5r[2] >>> 12);
            hd6      <= 19'(nh5r >>> 12);
            dnv6     <= 11'(nv5r >>> 20);
        end
    end

    // ---------------- L3：(dot-a)*inv、tt、半球 t ----------------
    logic               v7;
    tag_t               tag7;
    logic signed [44:0] psh7 [0:2];
    logic signed [11:0] tt3;
    logic signed [10:0] ht7;

    logic signed [19:0] w_da [0:2];
    always_comb begin
        for (int i = 0; i < 3; i++) begin
            w_da[i] = 20'(dot6[i]) - 20'(tag6.a_q16);
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            v7 <= 1'b0;
        end else if (en) begin
            v7      <= v6;
            tag7    <= tag6;
            for (int i = 0; i < 3; i++) begin
                psh7[i] <= w_da[i] * $signed({1'b0, tag6.inv});
            end
            tt3 <= 12'(12'sd256 - 12'(dnv6) + 12'(tag6.rim_lift));
            ht7 <= 11'(11'sd128 + 11'(hd6 >>> 9));
        end
    end

    // ---------------- L4：sh、k 的乘积、hemi 的乘积、tt*tt ----------------
    logic          v8;
    tag_t          tag8;
    logic [16:0]   pk8 [0:2][0:2];      // (256 - smul) * sh，3 灯 x 3 通道
    logic signed [30:0] ph8 [0:2];
    logic [16:0]   ptp4;                // tt^2 的乘积
    logic [8:0]    tt4;                 // 夹取后的 tt，随每一级带下去

    logic signed [44:0] w_shv [0:2];
    logic [8:0]         w_sh [0:2];
    always_comb begin
        for (int i = 0; i < 3; i++) begin
            w_shv[i] = psh7[i] >>> 24;
            w_sh[i]  = (w_shv[i] <= 45'sd0) ? 9'd0
                     : (w_shv[i] >= 45'sd256) ? 9'd256
                     : 9'(w_shv[i]);
        end
    end

    wire logic signed [11:0] w_tt = (tt3 <= 12'sd0) ? 12'sd0
                                  : (tt3 >= 12'sd256) ? 12'sd256 : tt3;
    wire logic [8:0] w_t7  = 9'(w_tt);
    wire logic [8:0] w_ht  = (ht7 <= 11'sd0) ? 9'd0
                           : (ht7 >= 11'sd256) ? 9'd256 : 9'(ht7);

    always_ff @(posedge clk) begin
        if (rst) begin
            v8 <= 1'b0;
        end else if (en) begin
            v8     <= v7;
            tag8   <= tag7;
            for (int i = 0; i < 3; i++) begin
                for (int c = 0; c < 3; c++) begin
                    pk8[i][c] <= (9'd256 - 9'(tag7.smul[c*9 +: 9])) * w_sh[i];
                end
            end
            for (int c = 0; c < 3; c++) begin
                ph8[c] <= sg_diff[c] * $signed({1'b0, w_ht});
            end
            tt4  <= w_t7;
            ptp4 <= 17'(w_t7) * 17'(w_t7);
        end
    end

    // ---------------- L5：k、hemi、tpow2 ----------------
    logic               v9;
    tag_t               tag9;
    logic [8:0]         k9 [0:2][0:2];
    logic [8:0]         k9r [0:2][0:2];
    logic signed [22:0] hemi9 [0:2];
    logic [8:0]         tp5;
    logic [8:0]         tt5;
    logic [16:0]        ptp5;

    wire logic [8:0]  w_tp5  = (tag8.rim_power > 4'd1) ? 9'(ptp4 >> 8) : tt4;
    wire logic [16:0] w_ptp5 = 17'(w_tp5) * 17'(tt4);

    always_comb begin
        for (int i = 0; i < 3; i++) begin
            for (int c = 0; c < 3; c++) begin
                k9[i][c] = 9'(tag8.smul[c*9 +: 9]) + 9'(pk8[i][c] >> 8);
            end
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            v9 <= 1'b0;
        end else if (en) begin
            v9     <= v8;
            tag9   <= tag8;
            for (int i = 0; i < 3; i++) begin
                for (int c = 0; c < 3; c++) begin
                    k9r[i][c] <= k9[i][c];
                end
            end
            for (int c = 0; c < 3; c++) begin
                hemi9[c] <= 23'(23'(gnd[c]) + 23'(ph8[c] >>> 8));
            end
            tp5  <= w_tp5;
            tt5  <= tt4;
            ptp5 <= w_ptp5;
        end
    end

    // ---------------- L6：k*weight、tpow3 ----------------
    logic            v10;
    tag_t            tag10;
    logic [29:0]     pkw10 [0:2][0:2];
    logic [8:0]      tp6;
    logic [8:0]      tt6;
    logic [16:0]     ptp6;
    logic signed [22:0] hm10 [0:2];

    wire logic [8:0]  w_tp6  = (tag9.rim_power > 4'd2) ? 9'(ptp5 >> 8) : tp5;
    wire logic [16:0] w_ptp6 = 17'(w_tp6) * 17'(tt5);

    always_ff @(posedge clk) begin
        if (rst) begin
            v10 <= 1'b0;
        end else if (en) begin
            v10   <= v9;
            tag10 <= tag9;
            for (int i = 0; i < 3; i++) begin
                for (int c = 0; c < 3; c++) begin
                    pkw10[i][c] <= k9r[i][c] * lw[i][c];   // 9x21
                end
            end
            for (int c = 0; c < 3; c++) begin
                hm10[c] <= hemi9[c];
            end
            tp6  <= w_tp6;
            tt6  <= tt5;
            ptp6 <= w_ptp6;
        end
    end

    // ---------------- L7：direct ----------------
    logic            v11;
    tag_t            tag11;
    logic [21:0]     dir11 [0:2];
    logic [21:0]     dir11r [0:2];
    logic signed [22:0] hm11 [0:2];
    logic [8:0]      tp7;
    logic [8:0]      tt7;
    logic [16:0]     ptp7;

    always_comb begin
        for (int c = 0; c < 3; c++) begin
            dir11[c] = 22'(pkw10[0][c] >> 8) + 22'(pkw10[1][c] >> 8)
                     + 22'(pkw10[2][c] >> 8);
        end
    end

    wire logic [8:0]  w_tp7  = (tag10.rim_power > 4'd3) ? 9'(ptp6 >> 8) : tp6;
    wire logic [16:0] w_ptp7 = 17'(w_tp7) * 17'(tt6);

    always_ff @(posedge clk) begin
        if (rst) begin
            v11 <= 1'b0;
        end else if (en) begin
            v11   <= v10;
            tag11 <= tag10;
            for (int c = 0; c < 3; c++) begin
                dir11r[c] <= dir11[c];
                hm11[c]   <= hm10[c];
            end
            tp7  <= w_tp7;
            tt7  <= tt6;
            ptp7 <= w_ptp7;
        end
    end

    // ---------------- L8：total ----------------
    logic               v12;
    tag_t               tag12;
    logic signed [23:0] tot12 [0:2];
    logic [8:0]         tp8;
    logic [8:0]         tt8;
    logic [16:0]        ptp8;

    wire logic [8:0]  w_tp8  = (tag11.rim_power > 4'd4) ? 9'(ptp7 >> 8) : tp7;
    wire logic [16:0] w_ptp8 = 17'(w_tp8) * 17'(tt7);

    always_ff @(posedge clk) begin
        if (rst) begin
            v12 <= 1'b0;
        end else if (en) begin
            v12   <= v11;
            tag12 <= tag11;
            for (int c = 0; c < 3; c++) begin
                tot12[c] <= 24'(dir11r[c]) + 24'(hm11[c]);
            end
            tp8  <= w_tp8;
            tt8  <= tt7;
            ptp8 <= w_ptp8;
        end
    end

    // ---------------- L9：albedo*total、rim_mix 的乘积 ----------------
    logic               v13;
    tag_t               tag13;
    logic signed [39:0] plit13 [0:2];
    logic signed [33:0] prmix13 [0:2];
    logic [8:0]         tp9;
    logic [8:0]         tt9;
    logic [16:0]        ptp9;

    wire logic [8:0]  w_tp9  = (tag12.rim_power > 4'd5) ? 9'(ptp8 >> 8) : tp8;
    wire logic [16:0] w_ptp9 = 17'(w_tp9) * 17'(tt8);

    always_ff @(posedge clk) begin
        if (rst) begin
            v13 <= 1'b0;
        end else if (en) begin
            v13   <= v12;
            tag13 <= tag12;
            for (int c = 0; c < 3; c++) begin
                plit13[c] <= $signed({1'b0, tag12.alb[c*16 +: 16]})
                             * $signed(tot12[c]);
            end
            for (int c = 0; c < 3; c++) begin
                prmix13[c] <= $signed({1'b0, tag12.rim_mix_q})
                              * (24'(tot12[c]) - 24'sd4096);   // 10x24
            end
            tp9  <= w_tp9;
            tt9  <= tt8;
            ptp9 <= w_ptp9;
        end
    end

    // ---------------- L10：lit、lin、rim_mix ----------------
    logic               v14;
    logic [8:0]         tp10;
    logic [8:0]         tt10;
    logic [16:0]        ptp10;
    logic signed [28:0] lin14 [0:2];
    logic signed [19:0] rmix14 [0:2];
    side_t              side14;

    wire logic [8:0]  w_tp10  = (tag13.rim_power > 4'd6) ? 9'(ptp9 >> 8) : tp9;
    wire logic [16:0] w_ptp10 = 17'(w_tp10) * 17'(tt9);

    logic signed [28:0] w_lit [0:2];
    logic signed [28:0] w_lin [0:2];
    always_comb begin
        for (int c = 0; c < 3; c++) begin
            w_lit[c] = 29'(plit13[c] >>> 12);
            w_lin[c] = (tag13.unlit
                        ? $signed({1'b0, tag13.alb[c*16 +: 16]})
                        : w_lit[c])
                     + 29'({tag13.emis[c*13 +: 13], 4'd0});
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            v14 <= 1'b0;
        end else if (en) begin
            v14        <= v13;
            side14.last      <= tag13.last;
            side14.covered   <= tag13.covered;
            side14.rim_on    <= tag13.rim_on;
            side14.rim_power <= tag13.rim_power;
            side14.rim_col   <= tag13.rim_col;
            for (int c = 0; c < 3; c++) begin
                lin14[c] <= w_lin[c];
            end
            rmix14[0] <= 20'(20'sd256 + 20'(prmix13[0] >>> 12));
            rmix14[1] <= 20'(20'sd256 + 20'(prmix13[1] >>> 12));
            rmix14[2] <= 20'(20'sd256 + 20'(prmix13[2] >>> 12));
            tp10   <= w_tp10;
            tt10   <= tt9;
            ptp10  <= w_ptp10;
        end
    end

    // ---------------- L11：tpow8 ----------------
    logic               v15;
    side_t              side15;
    logic signed [28:0] lin15 [0:2];
    logic signed [19:0] rmix15 [0:2];
    logic [8:0]         tpow15;

    wire logic [8:0] w_tp11 = (side14.rim_power > 4'd7) ? 9'(ptp10 >> 8) : tp10;

    always_ff @(posedge clk) begin
        if (rst) begin
            v15 <= 1'b0;
        end else if (en) begin
            v15    <= v14;
            side15 <= side14;
            for (int c = 0; c < 3; c++) begin
                lin15[c] <= lin14[c];
                rmix15[c] <= rmix14[c];
            end
            tpow15  <= w_tp11;
        end
    end


    // ---------------- L12：rim_color * tpow ----------------
    logic               v16;
    side_t              side16;
    logic signed [28:0] lin16 [0:2];
    logic signed [19:0] rmix16 [0:2];
    logic [20:0]        prim16 [0:2];

    always_ff @(posedge clk) begin
        if (rst) begin
            v16 <= 1'b0;
        end else if (en) begin
            v16    <= v15;
            side16 <= side15;
            for (int c = 0; c < 3; c++) begin
                lin16[c] <= lin15[c];
                prim16[c] <= 21'(side15.rim_col[c*13 +: 13]) * 21'(tpow15);
                rmix16[c] <= rmix15[c];
            end
        end
    end

    // ---------------- L13：rim_lin * rim_mix ----------------
    logic               v17;
    side_t              side17;
    logic signed [28:0] lin17 [0:2];
    logic signed [36:0] pcon17 [0:2];

    logic [16:0] w_rlin [0:2];
    always_comb begin
        for (int c = 0; c < 3; c++) begin
            w_rlin[c] = 17'(prim16[c] >> 8) << 4;
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            v17 <= 1'b0;
        end else if (en) begin
            v17    <= v16;
            side17 <= side16;
            for (int c = 0; c < 3; c++) begin
                lin17[c] <= lin16[c];
                pcon17[c] <= $signed({1'b0, w_rlin[c]}) * $signed(rmix16[c]);
            end
        end
    end

    // ---------------- L14：lin + rim ----------------
    logic               v18;
    logic               cov18, last18;
    logic signed [28:0] lin18 [0:2];

    always_ff @(posedge clk) begin
        if (rst) begin
            v18 <= 1'b0;
        end else if (en) begin
            v18    <= v17;
            cov18  <= side17.covered;
            last18 <= side17.last;
            for (int c = 0; c < 3; c++) begin
                lin18[c] <= lin17[c]
                          + (side17.rim_on ? 29'(pcon17[c] >>> 8) : 29'sd0);
            end
        end
    end

    // ---------------- L15：夹取与线性->sRGB 表读地址 ----------------
    logic       v19;
    logic       cov19, last19;
    logic [7:0] frac19 [0:2];
    logic [7:0] lutA19 [0:2];
    logic [7:0] lutB19 [0:2];

    logic signed [28:0] w_cl [0:2];
    logic [7:0]         w_idx [0:2];
    logic [7:0]         w_frac [0:2];
    always_comb begin
        for (int c = 0; c < 3; c++) begin
            w_cl[c]   = (lin18[c] < 29'sd0) ? 29'sd0
                      : (lin18[c] > 29'sd65535) ? 29'sd65535 : lin18[c];
            w_idx[c]  = 8'(w_cl[c] >>> 8);
            w_frac[c] = 8'(w_cl[c][7:0]);
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            v19 <= 1'b0;
        end else if (en) begin
            v19    <= v18;
            cov19  <= cov18;
            last19 <= last18;
            for (int c = 0; c < 3; c++) begin
                frac19[c] <= w_frac[c];
                lutA19[c] <= l2s_a[c][w_idx[c]];
                lutB19[c] <= l2s_b[c][9'(w_idx[c] + 8'd1)];
            end
        end
    end

    // ---------------- L16：插值 ----------------
    logic       v20;
    logic       cov20, last20;
    logic [7:0] out20 [0:2];
    logic [7:0] out20r [0:2];

    always_comb begin
        for (int c = 0; c < 3; c++) begin
            out20[c] = 8'((18'(lutA19[c]) * 18'(18'd256 - 18'(frac19[c]))
                          + 18'(lutB19[c]) * 18'(frac19[c]) + 18'd128) >> 8);
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            v20 <= 1'b0;
        end else if (en) begin
            v20    <= v19;
            cov20  <= cov19;
            last20 <= last19;
            for (int c = 0; c < 3; c++) begin
                out20r[c] <= out20[c];
            end
        end
    end

    // ---------------- L17：未覆盖像素换背景灰、输出 ----------------
    always_ff @(posedge clk) begin
        if (rst) begin
            m_valid <= 1'b0;
        end else if (en) begin
            m_valid <= v20;
            m_last  <= last20;
            if (cov20) begin
                m_rgb <= {out20r[0], out20r[1], out20r[2]};
            end else begin
                m_rgb <= {cfg_bg, cfg_bg, cfg_bg};
            end
        end
    end

endmodule
`default_nettype wire
