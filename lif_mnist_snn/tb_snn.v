// tb_snn.v : feeds T spike frames per image to snn.v and reports accuracy
`timescale 1ns/1ps

module tb_snn;
    localparam N = 784, T = 8;
    localparam IMGS = 200;             // must match --imgs in train.py

    reg  clk = 0, rst = 1, start = 0;
    reg  [N-1:0] spikes;
    wire [3:0] tstep, label;
    wire done;

    reg  [N-1:0] fr  [0:IMGS*T-1];     // T spike frames per image
    reg  [3:0]   lbl [0:IMGS-1];
    integer i, correct = 0;

    snn dut (clk, rst, start, spikes, tstep, done, label);
    always #5 clk = ~clk;
    always @(*) spikes = fr[i*T + tstep];      // present the frame the core asks for

    initial begin
        $readmemb("images.mem", fr);
        $readmemh("labels.mem", lbl);
        @(negedge clk); rst = 0;
        for (i = 0; i < IMGS; i = i + 1) begin
            start = 1; @(negedge clk); start = 0;
            wait (done); @(negedge clk);
            if (label == lbl[i]) correct = correct + 1;
        end
        $display("accuracy = %0d / %0d = %0.2f %%", correct, IMGS, 100.0 * correct / IMGS);
        $finish;
    end
endmodule
