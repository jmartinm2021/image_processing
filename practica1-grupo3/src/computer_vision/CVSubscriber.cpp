#include "computer_vision/CVSubscriber.hpp"

namespace computer_vision
{

CVGroup CVSubscriber::processing(
  const cv::Mat rgb,
  const cv::Mat depth,
  const cv::Mat disparity,
  const cv::Mat left_rect,
  const cv::Mat right_rect,
  const cv::Mat left_raw,
  const cv::Mat right_raw,
  const pcl::PointCloud<pcl::PointXYZRGB> in_pointcloud)
const
{
  cv::Mat out_rgb, out_depth, out_disparity, out_left_rect, out_right_rect, out_left_raw,
    out_right_raw;
  pcl::PointCloud<pcl::PointXYZRGB> out_pointcloud;
  static bool started = false;
  static int option = 0, color_selection = 0, dft_value = 0;
  static int hue_low = 0, hue_high = 255, sat_low = 0, sat_high = 255, val_low = 0, val_high = 255, blue_min = 0, blue_max = 255, green_min = 0, green_max = 255, red_min = 0, red_max = 255;

  if (!rgb.empty()) {
    cv::resize(rgb, out_rgb, cv::Size(), 0.5, 0.5);
    cv::imshow("Practica1", out_rgb);
  }

  if (!started) {
    cv::namedWindow("Practica1", cv::WINDOW_AUTOSIZE);
    cv::createTrackbar("Option", "Practica1", &option, 5);
    cv::createTrackbar("Color selection", "Practica1", &color_selection, 3);
    cv::createTrackbar("DFT value", "Practica1", &dft_value, 100);
    
    /*
    cv::createTrackbar("Hue Low", "Practica1", &hue_low, 255);
    cv::createTrackbar("Hue High", "Practica1", &hue_high, 255);
    cv::createTrackbar("Saturation Low", "Practica1", &sat_low, 255);
    cv::createTrackbar("Saturation High", "Practica1", &sat_high, 255);
    cv::createTrackbar("Value Low", "Practica1", &val_low, 255);
    cv::createTrackbar("Value High", "Practica1", &val_high, 255);
    */
    /*
    cv::createTrackbar("Blue Min", "Practica1", &blue_min, 255);
    cv::createTrackbar("Blue Max", "Practica1", &blue_max, 255);
    cv::createTrackbar("Green Min", "Practica1", &green_min, 255);
    cv::createTrackbar("Green Max", "Practica1", &green_max, 255);
    cv::createTrackbar("Red Min", "Practica1", &red_min, 255);
    cv::createTrackbar("Red Max", "Practica1", &red_min, 255);
    */
    
    started = true;
  }

  option = cv::getTrackbarPos("Option", "Practica1");
  color_selection = cv::getTrackbarPos("Color selection", "Practica1");
  dft_value = cv::getTrackbarPos("DFT value", "Practica1");

  /*
  hue_low = cv::getTrackbarPos("Hue Low", "Practica1");
  hue_high = cv::getTrackbarPos("Hue High", "Practica1");
  sat_low = cv::getTrackbarPos("Saturation Low", "Practica1");
  sat_high = cv::getTrackbarPos("Saturation High", "Practica1");
  val_low = cv::getTrackbarPos("Value Low", "Practica1");
  */

  /*
  val_high = cv::getTrackbarPos("Value High", "Practica1");
  blue_min = cv::getTrackbarPos("Blue Min", "Practica1");
  blue_max = cv::getTrackbarPos("Blue Max", "Practica1");
  green_min = cv::getTrackbarPos("Green Min", "Practica1");
  green_max = cv::getTrackbarPos("Green Max", "Practica1");
  red_min = cv::getTrackbarPos("Red Min", "Practica1");
  red_max = cv::getTrackbarPos("Red Max", "Practica1");
  */
  
  switch (option) {
    // Mostrar imagen en formato BGR
    case 0:
      cv::imshow("Practica1", out_rgb);
      break;
    
    // Convertir la imagen al espacio de color HSV
    case 1:
      if (!rgb.empty()) {
        cv::Mat hsv;
        cv::cvtColor(rgb, hsv, cv::COLOR_BGR2HSV);
        cv::resize(hsv, out_rgb, cv::Size(), 0.5, 0.5);
        cv::imshow("Practica1", out_rgb);
      }
      break;
    
    // Mostrar pelota rosa (Filtro con HSV)
    case 2:
      if (!rgb.empty()) {
        cv::Mat hsv, mask, result;
        cv::cvtColor(rgb, hsv, cv::COLOR_BGR2HSV);
        // cv::inRange(hsv, cv::Scalar(hue_low, sat_low, val_low), cv::Scalar(hue_high, sat_high, val_high), mask); // Esto es para ajustar con las barras comentadas arriba
        cv::inRange(hsv, cv::Scalar(140, 70, 70), cv::Scalar(190, 255, 255), mask);
        // Color opuesto -> cv::inRange(hsv, cv::Scalar((140+90)%180, 70, 70), cv::Scalar((190+90)%180, 255, 255), mask);
        cv::bitwise_and(rgb, rgb, result, mask);
        cv::resize(result, out_rgb, cv::Size(), 0.5, 0.5);
        cv::imshow("Practica1", out_rgb);
      }
      break;

    // Mostrar cubos colores (Filtro RGB)
    case 3:
      if (!rgb.empty()) {
        cv::Mat colorMask, result;
    
        if (color_selection == 0) {
          // Rojo
          // cv::inRange(rgb, cv::Scalar(blue_min, green_min, red_min), cv::Scalar(blue_max, green_max, red_max), colorMask); // Esto es para ajustar con las barras comentadas arriba
          cv::inRange(rgb, cv::Scalar(0, 0, 120), cv::Scalar(40, 80, 255), colorMask);
          // Color opuesto -> cv::inRange(rgb, cv::Scalar(255-0, 255-0, 255-120), cv::Scalar(255-40, 255-80, 255-255), colorMask);
        }
        else if (color_selection == 1) {
          // Azul
          cv::inRange(rgb, cv::Scalar(0, 85, 0), cv::Scalar(80, 255, 80), colorMask);
        }
        else if (color_selection == 2) {
          // Verde
          cv::inRange(rgb, cv::Scalar(100, 0, 0), cv::Scalar(255, 130, 60), colorMask);
        }
        else if (color_selection == 3) {
          // Amarillo
          cv::inRange(rgb, cv::Scalar(0, 160, 175), cv::Scalar(150, 255, 255), colorMask);
        }
    
        cv::bitwise_and(rgb, rgb, result, colorMask);
        cv::resize(result, out_rgb, cv::Size(), 0.5, 0.5);
        cv::imshow("Practica1", out_rgb);
      }
      break;

    // Filtro paso bajo
    case 4:
      if (!rgb.empty()) {
        cv::Mat gray, padded, complexI, mask;
        cv::cvtColor(rgb, gray, cv::COLOR_BGR2GRAY);

        // Obtener las dimensiones óptimas para la DFT (potencias de 2 cercanas al tamaño de la imagen)
        int m = cv::getOptimalDFTSize(gray.rows);
        int n = cv::getOptimalDFTSize(gray.cols);

        // Añadir bordes de ceros a la imagen para que tenga dimensiones óptimas para la DFT
        cv::copyMakeBorder(
            gray, padded, 0, m - gray.rows, 0, n - gray.cols, cv::BORDER_CONSTANT, cv::Scalar::all(0));

        padded.convertTo(padded, CV_32F);

        // Crear las matrices para la DFT: una con los datos de la imagen y otra con ceros (parte imaginaria)
        cv::Mat planes[] = {padded, cv::Mat::zeros(padded.size(), CV_32F)};
        cv::merge(planes, 2, complexI);
        cv::dft(complexI, complexI, cv::DFT_COMPLEX_OUTPUT);

        // Crear una máscara de paso bajo (frecuencias bajas) centrada en la imagen
        mask = cv::Mat::zeros(padded.size(), CV_32F);

        // Se dibuja un círculo blanco (valor 1) en el centro (frecuencias bajas).
        // Todo lo demás es negro (0), bloqueando altas frecuencias.
        cv::circle(mask, cv::Point(mask.cols / 2, mask.rows / 2), dft_value, cv::Scalar(1), -1);

        // Desplazar los cuadrantes de la imagen de Fourier para centrar las bajas frecuencias
        int cx = mask.cols / 2;
        int cy = mask.rows / 2;
        cv::Mat q0(mask, cv::Rect(0, 0, cx, cy));
        cv::Mat q1(mask, cv::Rect(cx, 0, cx, cy));
        cv::Mat q2(mask, cv::Rect(0, cy, cx, cy));
        cv::Mat q3(mask, cv::Rect(cx, cy, cx, cy));
        cv::Mat tmp;

        // Intercambiar los cuadrantes de la máscara
        q0.copyTo(tmp);
        q3.copyTo(q0);
        tmp.copyTo(q3);

        q1.copyTo(tmp);
        q2.copyTo(q1);
        tmp.copyTo(q2);

        // Aplicar la máscara a los coeficientes de la DFT multiplicando el espectro por la máscara
        cv::Mat filterPlanes[] = {mask, mask};
        cv::merge(filterPlanes, 2, mask);
        cv::mulSpectrums(complexI, mask, complexI, 0);

        // Calcular la inversa de la DFT para obtener la imagen filtrada en el dominio espacial
        cv::idft(complexI, complexI, cv::DFT_SCALE | cv::DFT_REAL_OUTPUT);

        // Normaliza los valores de la imagen resultante entre 0 y 255
        cv::normalize(complexI, complexI, 0, 255, cv::NORM_MINMAX);

        // Convierte la imagen a 8 bits
        complexI.convertTo(out_rgb, CV_8U);
        
        cv::resize(out_rgb, out_rgb, cv::Size(), 0.5, 0.5);
        cv::imshow("Practica1", out_rgb);
      }
      break;

    // Filtro paso alto
    case 5:
      if (!rgb.empty()) {
        cv::Mat gray, padded, complexI, mask;
        cv::cvtColor(rgb, gray, cv::COLOR_BGR2GRAY);

        // Obtener las dimensiones óptimas para la DFT (potencias de 2 cercanas al tamaño de la imagen)
        int m = cv::getOptimalDFTSize(gray.rows);
        int n = cv::getOptimalDFTSize(gray.cols);

        // Añadir bordes de ceros a la imagen para que tenga dimensiones óptimas para la DFT
        cv::copyMakeBorder(
            gray, padded, 0, m - gray.rows, 0, n - gray.cols, cv::BORDER_CONSTANT, cv::Scalar::all(0));

        padded.convertTo(padded, CV_32F);

        // Crear las matrices para la DFT: una con los datos de la imagen y otra con ceros (parte imaginaria)
        cv::Mat planes[] = {padded, cv::Mat::zeros(padded.size(), CV_32F)};
        cv::merge(planes, 2, complexI);
        cv::dft(complexI, complexI, cv::DFT_COMPLEX_OUTPUT);

        // Crear una máscara de paso alto (frecuencias altas) centrada en la imagen
        mask = cv::Mat::ones(padded.size(), CV_32F);

        // Se dibuja un círculo negro (0) en el centro (bloquea bajas frecuencias).
        // El resto de la máscara es blanco (1), dejando pasar las altas frecuencias.
        cv::circle(mask, cv::Point(mask.cols / 2, mask.rows / 2), dft_value, cv::Scalar(0), -1);

        // Desplazar los cuadrantes de la imagen de Fourier para centrar las altas frecuencias
        int cx = mask.cols / 2;
        int cy = mask.rows / 2;
        cv::Mat q0(mask, cv::Rect(0, 0, cx, cy));
        cv::Mat q1(mask, cv::Rect(cx, 0, cx, cy));
        cv::Mat q2(mask, cv::Rect(0, cy, cx, cy));
        cv::Mat q3(mask, cv::Rect(cx, cy, cx, cy));
        cv::Mat tmp;

        // Intercambiar los cuadrantes de la máscara
        q0.copyTo(tmp);
        q3.copyTo(q0);
        tmp.copyTo(q3);

        q1.copyTo(tmp);
        q2.copyTo(q1);
        tmp.copyTo(q2);

        // Aplicar la máscara a los coeficientes de la DFT multiplicando el espectro por la máscara
        cv::Mat filterPlanes[] = {mask, mask};
        cv::merge(filterPlanes, 2, mask);
        cv::mulSpectrums(complexI, mask, complexI, 0);

        // Calcular la inversa de la DFT para obtener la imagen filtrada en el dominio espacial
        cv::idft(complexI, complexI, cv::DFT_SCALE | cv::DFT_REAL_OUTPUT);

        // Normaliza los valores de la imagen resultante entre 0 y 255
        cv::normalize(complexI, complexI, 0, 255, cv::NORM_MINMAX);

        // Convierte la imagen a 8 bits
        complexI.convertTo(out_rgb, CV_8U);

        cv::resize(out_rgb, out_rgb, cv::Size(), 0.5, 0.5);
        cv::imshow("Practica1", out_rgb);
      }
      break;
  }

  cv::waitKey(3);

  return CVGroup(out_rgb, out_depth, out_disparity, out_left_rect, out_right_rect,
    out_left_raw, out_right_raw, out_pointcloud);
}

}
