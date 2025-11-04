#include "Unet++_MobileNetv2.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <opencv2/opencv.hpp>


inline static int32_t __clip(float val, float min, float max)
{
    float f = val <= min ? min : (val >= max ? max : val);
    return f;
}

static float deqnt_affine_to_f32(int8_t qnt, int32_t zp, float scale) 
{ 
    return ((float)qnt - (float)zp) * scale; 
}



/**
 * @brief 核心后处理函数
 */
int post_process(rknn_app_context_t *app_ctx, void *outputs, 
                 letterbox_t *letter_box, int src_img_w, int src_img_h, 
                 cv::Mat& final_mask)
{
    rknn_output *_outputs = (rknn_output *)outputs;

    // 1. 获取模型输出
    // Unet++ 通常只有一个输出
    if (app_ctx->io_num.n_output != 1) {
        printf("模型输出数量不为1，请检查！\n");
        return -1;
    }

    rknn_tensor_attr* output_attr = &app_ctx->output_attrs[0];
    void* output_data = _outputs[0].buf;

    // 假设输出格式为 NCHW: [1, 1, H, W] 或 [1, 2, H, W]
    int out_h = output_attr->dims[2];
    int out_w = output_attr->dims[3];
    int num_classes = output_attr->dims[1];

    if (num_classes != 1) {
        printf("警告: 模型输出类别不为1 (C=%d)，将只处理第一个通道。\n", num_classes);
    }
    
    cv::Mat mask_logits(out_h, out_w, CV_32FC1);

    // 2. 解量化 (如果需要)
    if (app_ctx->is_quant)
    {
        int8_t* out_data_i8 = (int8_t*)output_data;
        float scale = output_attr->scale;
        int32_t zp = output_attr->zp;

        for (int i = 0; i < out_h * out_w; ++i) {
            mask_logits.at<float>(i) = deqnt_affine_to_f32(out_data_i8[i], zp, scale);
        }
    }
    else
    {
        // 如果是 FP32 模型，直接拷贝
        memcpy(mask_logits.data, output_data, out_h * out_w * sizeof(float));
    }

    // 3. 阈值处理 (生成二值图)
    // 假设输出是 logits，通过 sigmoid 激活。阈值 0.5 对应 logit 0.0
    cv::Mat binary_mask_small;
    cv::threshold(mask_logits, binary_mask_small, 0.0, 255, cv::THRESH_BINARY);
    binary_mask_small.convertTo(binary_mask_small, CV_8UC1);

    // 4. 缩放到模型输入大小 (例如 640x640)
    cv::Mat binary_mask_model_size;
    cv::resize(binary_mask_small, binary_mask_model_size, 
               cv::Size(app_ctx->model_width, app_ctx->model_height), 
               0, 0, cv::INTER_NEAREST); // 分割必须用最近邻插值

    // 5. 还原到原始图像 (裁剪 + 缩放)
    // (这部分逻辑复用 YOLOv8 的 letterbox 还原)
    float scale = letter_box->scale;
    int x_pad = letter_box->x_pad;
    int y_pad = letter_box->y_pad;

    // 计算原图在 640x640 图像中的有效区域
    int scaled_w = (int)(src_img_w * scale);
    int scaled_h = (int)(src_img_h * scale);
    
    // 从 640x640 的掩码中裁剪出有效区域
    cv::Rect crop_rect(x_pad, y_pad, scaled_w, scaled_h);
    cv::Mat cropped_mask = binary_mask_model_size(crop_rect);

    // 缩放到原图大小
    cv::resize(cropped_mask, final_mask, 
               cv::Size(src_img_w, src_img_h), 
               0, 0, cv::INTER_NEAREST);

    return 0;
}