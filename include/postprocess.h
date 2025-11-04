#ifndef _RKNN_SEG_DEMO_POSTPROCESS_H_
#define _RKNN_SEG_DEMO_POSTPROCESS_H_

#include <stdint.h>
#include <vector>
#include "rknn_api.h"
#include "common.h"
#include "image_utils.h"
#include <opencv2/opencv.hpp>

/**
 * @brief 语义分割后处理
 * * @param app_ctx       应用上下文，包含模型信息
 * @param outputs       RKNN的原始输出
 * @param letter_box    预处理时的缩放/填充信息，用于坐标还原
 * @param src_img_w     原始图像宽度
 * @param src_img_h     原始图像高度
 * @param final_mask    [输出] 处理后得到的与原图一样大的黑白二值掩码
 * @return int 
 */
int post_process(rknn_app_context_t *app_ctx, void *outputs, 
                 letterbox_t *letter_box, int src_img_w, int src_img_h, 
                 cv::Mat& final_mask);

#endif //_RKNN_SEG_DEMO_POSTPROCESS_H_