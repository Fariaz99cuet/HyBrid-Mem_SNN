// snn.v : 784 -> 10 LIF spiking classifier. T timesteps of rate-coded input spikes,
// int8 weights, leak + threshold + soft reset, class = neuron with most output spikes.
// Only ACTIVE inputs read the weight memory.
`timescale 1ns/1ps

module snn #(
    parameter N    = 784,   // input pixels
    parameter M    = 10,    // output neurons
    parameter T    = 8,     // timesteps per image
    parameter W    = 8,     // weight bits (signed)
    parameter LEAK = 3      // leak: v <- v - (v >>> LEAK)   (x 0.875)
) (
    input            clk,
    input            rst,
    input            start,
    input  [N-1:0]   spikes,  // input spike frame for timestep `tstep`
    output reg [3:0] tstep,   // which frame the testbench must present
    output reg       done,
    output reg [3:0] label    // predicted digit
);

    reg signed [23:0] v [0:M-1];     // membrane potentials
    reg        [7:0]  cnt [0:M-1];   // output spike counts
    reg        [9:0]  idx;
    reg               busy;
    reg signed [23:0] vl;
    integer           j, k;

    reg [M*W-1:0] wmem [0:N-1];      // M weights of W bits per pixel
    reg    [23:0] thm  [0:0];        // firing threshold (written by train.py)
    initial begin
        $readmemh("weights.mem", wmem);
        $readmemh("th.mem", thm);
    end
    wire signed [23:0] TH   = thm[0];
    wire [M*W-1:0]     wrow = wmem[idx];

    always @(posedge clk) begin
        if (rst || (start && !busy)) begin
            busy  <= start && !rst;
            done  <= 1'b0;
            idx   <= 10'd0;
            tstep <= 4'd0;
            for (j = 0; j < M; j = j + 1) begin v[j] <= 24'sd0; cnt[j] <= 8'd0; end
        end
        else if (busy) begin
            if (idx < N) begin                     // integrate one timestep
                if (spikes[idx])                   // active input -> fetch + accumulate
                    for (j = 0; j < M; j = j + 1)
                        v[j] <= v[j] + $signed(wrow[j*W +: W]);
                idx <= idx + 10'd1;
            end
            else begin                             // end of timestep: leak, fire, reset
                for (j = 0; j < M; j = j + 1) begin
                    vl = v[j] - (v[j] >>> LEAK);
                    if (vl >= TH) begin
                        v[j]   <= vl - TH;         // soft reset
                        cnt[j] <= cnt[j] + 8'd1;
                    end
                    else v[j] <= vl;
                end
                idx <= 10'd0;
                if (tstep == T - 1) begin busy <= 1'b0; done <= 1'b1; end
                else tstep <= tstep + 4'd1;
            end
        end
        else done <= 1'b0;
    end

    // winner-take-all over the spike counts
    reg [7:0] best;
    always @(*) begin
        label = 4'd0;
        best  = cnt[0];
        for (k = 1; k < M; k = k + 1)
            if (cnt[k] > best) begin best = cnt[k]; label = k[3:0]; end
    end

endmodule
