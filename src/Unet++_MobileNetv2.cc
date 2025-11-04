#include <stdio.h>
#include <stdlib.h>
#include <string.h>  
#include <math.h>

#include "Unet++_MobileNetv2.h"
#include "common.h"
#include "file_utils.h"
#include "image_utils.h"


static void dump_tensor_attr(rknn_tensor_attr *attr)
{
    printf("  index=%d, name=%s, n_dims=%d, dims=[%d, %d, %d, %d], n_elems=%d, size=%d, fmt=%s, type=%s, qnt_type=%s, "
           "zp=%d, scale=%f\n",
           attr->index, attr->name, attr->n_dims, attr->dims[0], attr->dims[1], attr->dims[2], attr->dims[3],
           attr->n_elems, attr->size, get_format_string(attr->fmt), get_type_string(attr->type),
           get_qnt_type_string(attr->qnt_type), attr->zp, attr->scale);
}


int get_rknn_version(rknn_context &ctx, rknn_sdk_version &version)
{
  int ret = rknn_query(ctx, RKNN_QUERY_SDK_VERSION, &version, sizeof(rknn_sdk_version));
  if (ret < 0)
  {
    printf("=== rknn init error ret=%d\n", ret);
    return -1;
  }
  return 0;
}


int init_segmentation_model(const char *model_path, rknn_app_context_t *app_ctx)
{
    int ret;                 
    int model_len = 0;       
    char *model;              
    rknn_context ctx = 0;       


    model_len = read_data_from_file(model_path, &model);
    if (model == NULL)
    {
        printf("load_model fail!\n");
        return -1;
    }


    ret = rknn_init(&ctx, model, model_len, 0, NULL);

    free(model);

    if (ret < 0)
    {
        printf("rknn_init fail! ret=%d\n", ret);
        return -1;
    }


    rknn_sdk_version rknn_version; 

    ret = get_rknn_version(ctx, rknn_version);
    if (ret < 0)
    {
        printf("== get_rknn_version error ret=%d\n", ret);
        return -1;
    }
    printf("=== sdk api version: %s\n", rknn_version.api_version);
    printf("=== driver version: %s\n", rknn_version.drv_version);


    rknn_input_output_num io_num; 

    ret = rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));

    if (ret != RKNN_SUCC)
    {
        printf("rknn_query fail! ret=%d\n", ret);
        return -1;
    }

    printf("model input num: %d, output num: %d\n", io_num.n_input, io_num.n_output);


    printf("input tensors:\n");

    rknn_tensor_attr input_attrs[io_num.n_input];

    memset(input_attrs, 0, sizeof(input_attrs));

    for (int i = 0; i < io_num.n_input; i++)
    {

        input_attrs[i].index = i;

        ret = rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &(input_attrs[i]), sizeof(rknn_tensor_attr));
        if (ret != RKNN_SUCC)
        {
            printf("rknn_query fail! ret=%d\n", ret);
            return -1;
        }

        dump_tensor_attr(&(input_attrs[i]));
    }


    printf("output tensors:\n");

    rknn_tensor_attr output_attrs[io_num.n_output];

    memset(output_attrs, 0, sizeof(output_attrs));

    for (int i = 0; i < io_num.n_output; i++)
    {

        output_attrs[i].index = i;

        ret = rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &(output_attrs[i]), sizeof(rknn_tensor_attr));
        if (ret != RKNN_SUCC)
        {
            printf("rknn_query fail! ret=%d\n", ret);
            return -1;
        }

        dump_tensor_attr(&(output_attrs[i]));
    }


    app_ctx->rknn_ctx = ctx;


    if (output_attrs[0].qnt_type == RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC && output_attrs[0].type == RKNN_TENSOR_INT8)
    {
        app_ctx->is_quant = true;
    }
    else
    {
        app_ctx->is_quant = false;
    }


    app_ctx->io_num = io_num;


    app_ctx->input_attrs = (rknn_tensor_attr *)malloc(io_num.n_input * sizeof(rknn_tensor_attr));

    memcpy(app_ctx->input_attrs, input_attrs, io_num.n_input * sizeof(rknn_tensor_attr));


    app_ctx->output_attrs = (rknn_tensor_attr *)malloc(io_num.n_output * sizeof(rknn_tensor_attr));

    memcpy(app_ctx->output_attrs, output_attrs, io_num.n_output * sizeof(rknn_tensor_attr));


    if (input_attrs[0].fmt == RKNN_TENSOR_NCHW)
    {

        printf("model is NCHW input fmt\n");
        app_ctx->model_channel = input_attrs[0].dims[1]; // 通道数在第二个维度
        app_ctx->model_height = input_attrs[0].dims[2];  // 高度在第三个维度
        app_ctx->model_width = input_attrs[0].dims[3];   // 宽度在第四个维度
    }
    else
    {
        // NHWC格式: [Batch, Height, Width, Channel]
        printf("model is NHWC input fmt\n");
        app_ctx->model_height = input_attrs[0].dims[1];  // 高度在第二个维度
        app_ctx->model_width = input_attrs[0].dims[2];   // 宽度在第三个维度
        app_ctx->model_channel = input_attrs[0].dims[3]; // 通道数在第四个维度
    }

    // 打印解析出的模型输入尺寸
    printf("model input height=%d, width=%d, channel=%d\n",
           app_ctx->model_height, app_ctx->model_width, app_ctx->model_channel);

    // 所有初始化步骤完成，返回0表示成功
    return 0;
}



int release_segmentation_model(rknn_app_context_t *app_ctx)
{
    if (app_ctx->input_attrs != NULL)
    {
        free(app_ctx->input_attrs);
        app_ctx->input_attrs = NULL;
    }


    if (app_ctx->output_attrs != NULL)
    {
        free(app_ctx->output_attrs);
        app_ctx->output_attrs = NULL;
    }


    if (app_ctx->rknn_ctx != 0)
    {
        rknn_destroy(app_ctx->rknn_ctx);
        app_ctx->rknn_ctx = 0;
    }

    return 0;
}



int inference_segmentation_model(rknn_app_context_t *app_ctx, image_buffer_t *img, cv::Mat& final_mask)
{
    int ret;                                 
    image_buffer_t dst_img;                     
    letterbox_t letter_box;                     
    rknn_input inputs[app_ctx->io_num.n_input];  
    rknn_output outputs[app_ctx->io_num.n_output]; 
    int bg_color = 114;   


    // 检查传入的指针是否为空，保证程序健壮性
    if ((!app_ctx) || !(img))
    {
        return -1;
    }


    // --- 初始化/清零 局部变量 ---
    // 清零letterbox信息结构体
    memset(&letter_box, 0, sizeof(letterbox_t));
    // 清零目标图像缓冲区结构体
    memset(&dst_img, 0, sizeof(image_buffer_t));
    // 清零rknn输入数组
    memset(inputs, 0, sizeof(inputs));
    // 清零rknn输出数组
    memset(outputs, 0, sizeof(outputs));

    // Pre Process
    dst_img.width = app_ctx->model_width;
    dst_img.height = app_ctx->model_height;
    dst_img.format = IMAGE_FORMAT_RGB888;                      // 设置目标图像的格式为RGB888
    dst_img.size = get_image_size(&dst_img);                   // 计算目标图像所需内存大小
    dst_img.virt_addr = (unsigned char *)malloc(dst_img.size); // 为目标图像数据分配内存
    // 检查内存是否分配成功
    if (dst_img.virt_addr == NULL)
    {
        printf("malloc buffer size:%d fail!\n", dst_img.size);
        return -1;
    }


    ret = convert_image_with_letterbox(img, &dst_img, &letter_box, bg_color);
    if (ret < 0)
    {
        printf("convert_image_with_letterbox fail! ret=%d\n", ret);
        return -1;
    }


    inputs[0].index = 0;                   
    inputs[0].type = RKNN_TENSOR_UINT8;   
    inputs[0].fmt = RKNN_TENSOR_NHWC;     
    inputs[0].size = app_ctx->model_width * app_ctx->model_height * app_ctx->model_channel;
    inputs[0].buf = dst_img.virt_addr;    


    ret = rknn_inputs_set(app_ctx->rknn_ctx, app_ctx->io_num.n_input, inputs);
    if (ret < 0)
    {
        printf("rknn_input_set fail! ret=%d\n", ret);
        return -1;
    }


    printf("rknn_run\n");
    ret = rknn_run(app_ctx->rknn_ctx, nullptr);
    if (ret < 0)
    {
        printf("rknn_run fail! ret=%d\n", ret);
        return -1;
    }

    memset(outputs, 0, sizeof(outputs));

    for (int i = 0; i < app_ctx->io_num.n_output; i++)
    {
        outputs[i].index = i;
        outputs[i].want_float = (!app_ctx->is_quant);
    }


    ret = rknn_outputs_get(app_ctx->rknn_ctx, app_ctx->io_num.n_output, outputs, NULL);
    if (ret < 0)
    {
        printf("rknn_outputs_get fail! ret=%d\n", ret);
        goto out;
    }


    ret = post_process(app_ctx, outputs, &letter_box, img->width, img->height, final_mask);
    if (ret != 0) {
        printf("post_process fail! ret=%d\n", ret);
        goto out;
    }


    rknn_outputs_release(app_ctx->rknn_ctx, app_ctx->io_num.n_output, outputs);


    return 0;

// --- 清理和错误处理 ---
out:
    if (dst_img.virt_addr != NULL)
    {
        free(dst_img.virt_addr);
    }
    return ret;
}