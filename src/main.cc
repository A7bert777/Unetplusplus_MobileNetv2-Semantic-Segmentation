#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "Unet++_MobileNetv2.h"
#include "image_utils.h"
#include "file_utils.h"
#include "image_drawing.h"
#include <string> 
#include <chrono>  
#include <vector> 
#include <iostream>
#include <dirent.h>
#include <sys/types.h>  
#include <unistd.h>  
#include <cstring>
#include <opencv2/opencv.hpp>  


int read_image_opencv(const char* path, image_buffer_t* image) 
{
    cv::Mat cv_img = cv::imread(path, cv::IMREAD_COLOR);
    if (cv_img.empty()) return -1;

    // 统一转换为RGB格式
    cv::Mat rgb_img;
    if (cv_img.channels() == 4) 
    {
        cv::cvtColor(cv_img, rgb_img, cv::COLOR_BGRA2RGB);
    } 
    else 
    {
        cv::cvtColor(cv_img, rgb_img, cv::COLOR_BGR2RGB);
    }

    // 设置图像参数
    image->format = IMAGE_FORMAT_RGB888;
    image->width = rgb_img.cols;
    image->height = rgb_img.rows;
    
    // 复制数据
    int size = rgb_img.total() * rgb_img.channels();
    image->virt_addr = (unsigned char*)malloc(size);
    memcpy(image->virt_addr, rgb_img.data, size);
    
    return 0;
}



//去除文件地址&后缀
std::string extractFileNameWithoutExtension(const std::string& path) 
{  
    auto pos = path.find_last_of("/\\");  
    std::string filename = (pos == std::string::npos) ? path : path.substr(pos + 1);  
      
    // 查找并去除文件后缀  
    pos = filename.find_last_of(".");  
    if (pos != std::string::npos) {  
        filename = filename.substr(0, pos);  
    }  
      
    return filename;  
}

// 处理一个文件夹中的所有图像文件  
void processImagesInFolder(const std::string& folderPath, rknn_app_context_t* rknn_app_ctx, const std::string& outputFolderPath) 
{  
    DIR *dir = opendir(folderPath.c_str());  
    if (dir == nullptr) {  
        perror("opendir");  
        return;  
    }  
  
    struct dirent *entry;  
    while ((entry = readdir(dir)) != nullptr) 
    {  
        std::string fileName = entry->d_name;  
        std::string fullPath = folderPath + "/" + fileName;  
         // 检查文件扩展名  
        if ((fileName.size() >= 4 && strcmp(fileName.c_str() + fileName.size() - 4, ".jpg") == 0) ||  
            (fileName.size() >= 5 && strcmp(fileName.c_str() + fileName.size() - 5, ".jpeg") == 0) ||  
            (fileName.size() >= 4 && strcmp(fileName.c_str() + fileName.size() - 4, ".png") == 0)) {  
  
            std::string outputFileName = outputFolderPath + "/" + extractFileNameWithoutExtension(fullPath) + "_out.png";  
  
            int ret;  
            image_buffer_t src_image;  
            memset(&src_image, 0, sizeof(image_buffer_t));  
            ret = read_image_opencv(fullPath.c_str(), &src_image); 

  
            if (ret != 0) {  
                printf("read image fail! ret=%d image_path=%s\n", ret, fullPath.c_str());  
                continue;  
            }  
  

            cv::Mat segmentation_mask;
            
            ret = inference_segmentation_model(rknn_app_ctx, &src_image, segmentation_mask);
            if (ret != 0) {  
                printf("inference_yolov8_model fail! ret=%d\n", ret);  
                if (src_image.virt_addr != NULL) {  
                    free(src_image.virt_addr);  
                }  
                continue;  
            } 

 
            cv::imwrite(outputFileName.c_str(), segmentation_mask);
  
            if (src_image.virt_addr != NULL) 
            {  
                free(src_image.virt_addr);  
            }  
        }  
    }  
  
    closedir(dir);  
}   
  
int main(int argc, char **argv)  
{   
    const std::string modelPath = "/home/firefly/rknn_play/Unetplusplus_MobileNetv2-Semantic-Segmentation/model/test.rknn";  
    const std::string imageFolder = "/home/firefly/rknn_play/Unetplusplus_MobileNetv2-Semantic-Segmentation/inputimage";  
    const std::string outputFolder = "/home/firefly/rknn_play/Unetplusplus_MobileNetv2-Semantic-Segmentation/outputimage"; 
    
    int ret;  
    rknn_app_context_t rknn_app_ctx;  
    memset(&rknn_app_ctx, 0, sizeof(rknn_app_context_t)); 


    ret = init_segmentation_model(modelPath.c_str(), &rknn_app_ctx);
    if (ret != 0) 
    {  
        printf("init_segmentation_model fail! ret=%d model_path=%s\n", ret, modelPath.c_str()); 
        return -1;  
    }      

    processImagesInFolder(imageFolder, &rknn_app_ctx, outputFolder); 

    ret = release_segmentation_model(&rknn_app_ctx);

    if (ret != 0) 
    {  
        printf("release_segmentation_model fail! ret=%d\n", ret);
    }  

    return 0;  
}