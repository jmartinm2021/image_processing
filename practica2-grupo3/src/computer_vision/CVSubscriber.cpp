/*
  Copyright (c) 2025 José Miguel Guerrero Hernández

  This file is licensed under the terms of the MIT license.
  See the LICENSE file in the root of this repository
*/

#include "computer_vision/CVSubscriber.hpp"
#include <unordered_map>

namespace computer_vision
{

/**
   TO-DO: Default - the output images are half the size of the input and pointcloud are the same as the input
 */

std::vector<cv::Point2f> click_points;

// Funcion de callback, almacecna la posicion del raton cuando hace click
void on_mouse(int event, int x, int y, int, void*) {
  if (event == cv::EVENT_LBUTTONDOWN) {
    click_points.push_back(cv::Point2f(static_cast<float>(x), static_cast<float>(y)));
  }
}

CVGroup CVSubscriber::processing(
  const cv::Mat color,
  const cv::Mat depth,
  const cv::Mat disparity,
  const cv::Mat left_rect,
  const cv::Mat right_rect,
  const cv::Mat left_raw,
  const cv::Mat right_raw,
  const pcl::PointCloud<pcl::PointXYZRGB> in_pointcloud)
const
{
  cv::Mat out_color, out_depth, out_disparity, out_left_rect, out_right_rect, out_left_raw, out_right_raw;
  std::unordered_map<std::string, cv::Scalar> rect_colors;
  pcl::PointCloud<pcl::PointXYZRGB> out_pointcloud;
  static bool started = false;
  static int option = 0, hough_accumulator = 0, area = 0;

  static int last_option = -1;

  if (!color.empty()) {
    cv::resize(color, out_color, cv::Size(), 0.5, 0.5);
    cv::imshow("Practica2", out_color);
  }

  if (!started) {
    // Crear las barras
    cv::namedWindow("Practica2", cv::WINDOW_AUTOSIZE);
    cv::createTrackbar("Option", "Practica2", &option, 5);
    cv::createTrackbar("Hough accumulator", "Practica2", &hough_accumulator, 255);
    cv::createTrackbar("Area", "Practica2", &area, 20000);
    cv::setMouseCallback("Practica2", on_mouse, 0);
    started = true;
  }

  // Cuando se pasa de opcion se vacia el array de puntos y se quita el histograma
  if (option != last_option) {
    click_points.clear();
    last_option = option;
    cv::destroyWindow("Histograms");
  }

  option = cv::getTrackbarPos("Option", "Practica2");
  hough_accumulator = cv::getTrackbarPos("Hough accumulator", "Practica2");
  area = cv::getTrackbarPos("Area", "Practica2");

  switch (option)
  {
  case 0:
    cv::imshow("Practica2", out_color);
    break;
  
  // Zoom con 4 clicks
  case 1:
    if (!out_color.empty()) {
      // Aplica la transformacion afin, con los 4 clicks
      if (click_points.size() == 4) {
        // Puntos de origen
        cv::Point2f pts_origen[4];
        pts_origen[0] = cv::Point2f(0.f, 0.f);
        pts_origen[1] = cv::Point2f(out_color.cols - 1.f, 0.f);
        pts_origen[2] = cv::Point2f(0.f, out_color.rows - 1.f);
        pts_origen[3] = cv::Point2f(out_color.cols, out_color.rows - 1.f);

        // Puntos seleccionados por el usuario (destino).
        cv::Point2f pts_mod[4];
        pts_mod[0] = click_points[0];
        pts_mod[1] = click_points[1];
        pts_mod[2] = click_points[2];
        pts_mod[3] = click_points[3];

        // Transformada
        cv::Mat M = cv::getAffineTransform(pts_mod, pts_origen);
        cv::Mat dst;
        cv::warpAffine(out_color, dst, M, out_color.size());

        cv::imshow("Practica2", dst);

      }
      // Si se clica otra vez se resetea
      else if (click_points.size() == 5) {
        click_points.clear();
        cv::imshow("Practica2", out_color);
      } 
      // Mostrar los puntos numerados.
      else {
        for (size_t i = 0; i < click_points.size(); ++i) {
          cv::putText(out_color, std::to_string(i + 1), click_points[i],
                    cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(0, 0, 255), 2);
        }
        cv::imshow("Practica2", out_color);
      }
 
    }
    break;

  // Ventana nueva, histograma, histograma ecualizado y exposicion
  case 2:
    if (!color.empty()) {
      // Separar canales BGR
      std::vector<cv::Mat> bgr_planes;
      cv::split(color, bgr_planes);

      int histSize = 256;
      float range[] = {0, 256};
      const float* histRange = {range};
      bool uniform = true, accumulate = false;

      // Calcular histogramas originales
      cv::Mat b_hist, g_hist, r_hist;
      cv::calcHist(&bgr_planes[0], 1, 0, cv::Mat(), b_hist, 1, &histSize, &histRange, uniform, accumulate);
      cv::calcHist(&bgr_planes[1], 1, 0, cv::Mat(), g_hist, 1, &histSize, &histRange, uniform, accumulate);
      cv::calcHist(&bgr_planes[2], 1, 0, cv::Mat(), r_hist, 1, &histSize, &histRange, uniform, accumulate);

      // Crear imagen para graficar histogramas
      int hist_w = 512, hist_h = 400;
      int bin_w = cvRound((double)hist_w / histSize);
      cv::Mat histImage(hist_h, hist_w, CV_8UC3, cv::Scalar(0, 0, 0));

      // Normalizar y graficar
      cv::normalize(b_hist, b_hist, 0, histImage.rows, cv::NORM_MINMAX);
      cv::normalize(g_hist, g_hist, 0, histImage.rows, cv::NORM_MINMAX);
      cv::normalize(r_hist, r_hist, 0, histImage.rows, cv::NORM_MINMAX);

      // Dibuja las curvas del histograma normalizado para cada canal de color
      for (int i = 1; i < histSize; i++) {
        cv::line(histImage, cv::Point(bin_w * (i - 1), hist_h - cvRound(b_hist.at<float>(i - 1))),
              cv::Point(bin_w * (i), hist_h - cvRound(b_hist.at<float>(i))), cv::Scalar(255, 0, 0), 2, 8, 0); // Azul
        cv::line(histImage, cv::Point(bin_w * (i - 1), hist_h - cvRound(g_hist.at<float>(i - 1))),
              cv::Point(bin_w * (i), hist_h - cvRound(g_hist.at<float>(i))), cv::Scalar(0, 255, 0), 2, 8, 0); // Verde
        cv::line(histImage, cv::Point(bin_w * (i - 1), hist_h - cvRound(r_hist.at<float>(i - 1))),
              cv::Point(bin_w * (i), hist_h - cvRound(r_hist.at<float>(i))), cv::Scalar(0, 0, 255), 2, 8, 0); // Rojo
      }

      // Aplicar ecualización del histograma por canal
      cv::Mat b_eqhist, g_eqhist, r_eqhist;
      cv::equalizeHist(bgr_planes[0], b_eqhist);
      cv::equalizeHist(bgr_planes[1], g_eqhist);
      cv::equalizeHist(bgr_planes[2], r_eqhist);

      // Calcular los histogramas de los canales ecualizados
      cv::Mat b_histeq, g_histeq, r_histeq;
      cv::calcHist(&b_eqhist, 1, 0, cv::Mat(), b_histeq, 1, &histSize, &histRange, uniform, accumulate);
      cv::calcHist(&g_eqhist, 1, 0, cv::Mat(), g_histeq, 1, &histSize, &histRange, uniform, accumulate);
      cv::calcHist(&r_eqhist, 1, 0, cv::Mat(), r_histeq, 1, &histSize, &histRange, uniform, accumulate);

      // Normalizar histogramas ecualizados para graficar
      cv::Mat histImageEq(hist_h, hist_w, CV_8UC3, cv::Scalar(0, 0, 0) );
      cv::normalize(b_histeq, b_histeq, 0, histImage.rows, cv::NORM_MINMAX, -1, cv::Mat() );
      cv::normalize(g_histeq, g_histeq, 0, histImage.rows, cv::NORM_MINMAX, -1, cv::Mat() );
      cv::normalize(r_histeq, r_histeq, 0, histImage.rows, cv::NORM_MINMAX, -1, cv::Mat() );

      // Dibujar líneas de intensidad para los histogramas ecualizados
      for (int i = 1; i < histSize; i++) {
        cv::line(
          histImageEq, cv::Point(bin_w * (i - 1), hist_h - cvRound(b_histeq.at<float>(i - 1)) ),
          cv::Point(bin_w * (i), hist_h - cvRound(b_histeq.at<float>(i)) ),
          cv::Scalar(255, 0, 0), 2, 8, 0); // Azul
        cv::line(
          histImageEq, cv::Point(bin_w * (i - 1), hist_h - cvRound(g_histeq.at<float>(i - 1)) ),
          cv::Point(bin_w * (i), hist_h - cvRound(g_histeq.at<float>(i)) ),
          cv::Scalar(0, 255, 0), 2, 8, 0); // Verde
        cv::line(
          histImageEq, cv::Point(bin_w * (i - 1), hist_h - cvRound(r_histeq.at<float>(i - 1)) ),
          cv::Point(bin_w * (i), hist_h - cvRound(r_histeq.at<float>(i)) ),
          cv::Scalar(0, 0, 255), 2, 8, 0); // Rojo
      }

      // Reconstruir imagen a color desde canales ecualizados
      std::vector<cv::Mat> equalized;
      equalized.push_back(b_eqhist);
      equalized.push_back(g_eqhist);
      equalized.push_back(r_eqhist);
      // Merge channels
      cv::Mat equalized_image;
      cv::merge(equalized, equalized_image);

      // Comparar histogramas antes y después de la ecualización usando correlación
      double corr_r = cv::compareHist(r_hist, r_histeq, cv::HISTCMP_CORREL);
      double corr_g = cv::compareHist(g_hist, g_histeq, cv::HISTCMP_CORREL);
      double corr_b = cv::compareHist(b_hist, b_histeq, cv::HISTCMP_CORREL);

      // Crear cadenas de texto con los resultados de correlación
      std::string text_r = "CompR: " + std::to_string(corr_r);
      std::string text_g = "CompG: " + std::to_string(corr_g);
      std::string text_b = "CompB: " + std::to_string(corr_b);
      
      // Usamos addWeighted para combinar las imágenes y controlar la transparencia
      cv::Mat combined_histograms;
      cv::addWeighted(histImage, 1, histImageEq, 0.4, 0.0, combined_histograms);

      // Mostrar valores de correlación en la imagen
      cv::putText(combined_histograms, text_r, cv::Point(10, 20), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 255), 1);
      cv::putText(combined_histograms, text_g, cv::Point(10, 40), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 0), 1);
      cv::putText(combined_histograms, text_b, cv::Point(10, 60), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 0, 0), 1);

      // Evaluación de exposición
      double mean_intensity = cv::mean(color)[0];
      std::string exposure_status;
      if (mean_intensity < 65) {
          exposure_status = "Underexposed";
      } else if (mean_intensity > 190) {
          exposure_status = "Overexposed";
      } else {
          exposure_status = "Well exposed";
      }
      cv::putText(combined_histograms, "Exposicion: " + exposure_status, cv::Point(10, 80), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 255), 1);

      cv::imshow("Histograms", combined_histograms);
      cv::resize(equalized_image, equalized_image, cv::Size(), 0.5, 0.5);
      cv::imshow("Practica2", equalized_image);
  }
  break;
  
  // Detección de líneas con la transformada de Hough
  case 3:
    if (!out_color.empty()){
      cv::Mat dst, src;
      std::vector<cv::Vec2f> lines;

      // Pasar a escala de grises
      cv::cvtColor(out_color, src, cv::COLOR_BGR2GRAY);

      // Detectar bordes con Canny
      Canny(src, dst, 50, 200, 3);

      // Detectar líneas con Hough: resolución 1 píxel, ángulo 1 grado, umbral del trackbar
      cv::HoughLines(dst, lines, 1, CV_PI / 180, hough_accumulator, 0, 0);

      // Vector para almacenar líneas no duplicadas
      std::vector<cv::Vec2f> filtered_lines;
      const float rho_thresh = 15; // Tolerancia en distancia (rho)
      const float theta_thresh = CV_PI / 30; // Tolerancia angular

      // Eliminar lineas duplicadas
      for (size_t i = 0; i < lines.size(); i++) {
        float rho1 = lines[i][0], theta1 = lines[i][1];
        bool is_duplicate = false;

        // Compara si son casi iguales (duplicadas)
        for (size_t j = 0; j < filtered_lines.size(); j++) {
            float rho2 = filtered_lines[j][0], theta2 = filtered_lines[j][1];
            if (std::abs(rho1 - rho2) < rho_thresh && std::abs(theta1 - theta2) < theta_thresh) {
                is_duplicate = true;
                break;
            }
        }
        
        // Si no es duplicada
        if (!is_duplicate) {
            filtered_lines.push_back(lines[i]);
        }
      }

      // Dibuja las líneas detectadas en la imagen original
      for (size_t i = 0; i < filtered_lines.size(); i++) {
        float rho = filtered_lines[i][0], theta = filtered_lines[i][1];
        cv::Point pt1, pt2;
        double a = cos(theta), b = sin(theta);
        double x0 = a * rho, y0 = b * rho;

        // Calcula los puntos extremos de la línea (extensión grande para visualizar bien)
        pt1.x = cvRound(x0 + 1000 * (-b));
        pt1.y = cvRound(y0 + 1000 * (a));
        pt2.x = cvRound(x0 - 1000 * (-b));
        pt2.y = cvRound(y0 - 1000 * (a));

        // Dibuja la línea sobre la imagen en rojo
        cv::line(out_color, pt1, pt2, cv::Scalar(0, 0, 255), 3, cv::LINE_AA);
      }

      // Muestra el número total de líneas detectadas tras el filtrado
      int num_lines = filtered_lines.size();
      cv::putText(out_color, std::to_string(num_lines), cv::Point(20, 40),
                    cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(0, 0, 0), 2);
      cv::imshow("Practica2", out_color);
    }
    break;
  
  case 4:
    if (!out_color.empty()) {
        cv::Mat hsv, mask, gray, result;
        std::vector<cv::Vec3f> circles;

        // Convertir la imagen de BGR a HSV para facilitar la segmentación por color
        cv::cvtColor(out_color, hsv, cv::COLOR_BGR2HSV);

        // Filtro rosa
        cv::Scalar lower_pink(140, 70, 70);
        cv::Scalar upper_pink(190, 255, 255);
        cv::inRange(hsv, lower_pink, upper_pink, mask);
        cv::bitwise_and(out_color, out_color, result, mask);

        // Convertir la imagen filtrada a escala de grises para el procesamiento con HoughCircles
        cv::cvtColor(result, gray, cv::COLOR_BGR2GRAY);

        // Aplicar un desenfoque mediano para reducir el ruido y mejorar la detección de círculos
        cv::medianBlur(gray, gray, 5);

        // Detectar círculos usando la Transformada de Hough
        cv::HoughCircles(
            gray,         // Imagen de entrada en escala de grises
            circles,      // Vector donde se almacenarán los círculos detectados (x, y, radio)
            cv::HOUGH_GRADIENT, // Método de detección
            1,            // Inverso de la resolución de acumulador (1 = igual resolución)
            gray.rows / 16, // Distancia mínima entre centros de círculos detectados
            100,          // Parámetro 1: umbral para el detector de bordes interno
            30,           // Parámetro 2: umbral del centro del acumulador
            1,            // Radio mínimo
            0             // Radio máximo (0 = sin límite)
        );

        // Recorrer los círculos detectados y dibujarlos en la imagen original
        for (size_t i = 0; i < circles.size(); i++) {
            cv::Vec3f c = circles[i];
            cv::Point center(cvRound(c[0]), cvRound(c[1]));
            int radius = cvRound(c[2]);

            // Dibujar el centro del círculo (verde)
            cv::circle(out_color, center, 1, cv::Scalar(0, 255, 0), 3, cv::LINE_AA);

            // Mostrar la imagen con los círculos detectados
            cv::circle(out_color, center, radius, cv::Scalar(255, 0, 0), 3, cv::LINE_AA);
        }

        cv::imshow("Practica2", out_color);
    }
    break;
    
 
  case 5:
    if (!out_color.empty()) {
      cv::Mat gray, edges;
      std::vector<std::vector<cv::Point>> contours;
      std::vector<cv::Vec4i> hierarchy;

      // Convertir a escala de grises y detectar bordes
      cv::cvtColor(out_color, gray, cv::COLOR_BGR2GRAY);
      cv::Canny(gray, edges, 50, 200, 3);

      // Encontrar contornos
      cv::findContours(edges, contours, hierarchy, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

      // Variables persistentes para asignar y recordar colores e identificadores
      static std::map<int, cv::Scalar> rect_colors; // Mapa persistente para IDs únicos
      static std::vector<cv::Point2f> prev_centroids; // Almacenar centroides previos
      static int unique_id = 0; // Contador de identificadores únicos

      const double DIST_THRESHOLD = 30.0; // Distancia máxima para considerar "mismo rectángulo"

      int rectangle_count = 0;

      // Iterar sobre cada contorno encontrado
      for (size_t i = 0; i < contours.size(); i++) {
        std::vector<cv::Point> approx;
        cv::approxPolyDP(contours[i], approx, cv::arcLength(contours[i], true) * 0.02, true);

        // Aproximar el contorno a un polígono
        if (approx.size() == 4 && cv::isContourConvex(approx)) {
          double area_of_contour = cv::contourArea(approx);
          cv::Rect bounding_rect = cv::boundingRect(approx);
          double aspect_ratio = static_cast<double>(bounding_rect.width) / bounding_rect.height;

          // Filtrar solo rectángulos grandes y no cuadrados (aspect ratio diferente de ~1)
          if (area_of_contour > area && (aspect_ratio < 0.9 || aspect_ratio > 1.1)) {
            // Calcular el centroide del rectángulo
            cv::Moments m = cv::moments(approx);
            float Cx = static_cast<float>(m.m10 / m.m00);
            float Cy = static_cast<float>(m.m01 / m.m00);
            cv::Point2f current_centroid(Cx, Cy);

            // Buscar rectángulo previo más cercano
            int matched_id = -1;
            double min_distance = DIST_THRESHOLD;

            for (auto& [id, prev_centroid] : rect_colors) {
              double distance = std::sqrt(std::pow(prev_centroids[id].x - Cx, 2) +
                                          std::pow(prev_centroids[id].y - Cy, 2));
              if (distance < min_distance) {
                matched_id = id;
                min_distance = distance;
              }
            }

            // Si no se encontró uno cercano, asignar nuevo ID y color (azul, verde o amarillo)
            if (matched_id == -1) {
              // Nuevo rectángulo, asignar un nuevo ID y color dentro del espectro azul, verde y amarillo
              matched_id = unique_id++;
              int blue = rand() % 256; // Rango completo de azul
              int green = rand() % 256; // Rango completo de verde
              int red = rand() % 100; // Limitar el rojo para crear azul, verde o amarillo
              rect_colors[matched_id] = cv::Scalar(blue, green, red); // Asignar color
              prev_centroids.push_back(current_centroid);
            }
            

            cv::Scalar rect_color = rect_colors[matched_id];

            // Dibujar el contorno y la información
            cv::drawContours(out_color, std::vector<std::vector<cv::Point>>{approx}, -1, rect_color, 2);
            cv::circle(out_color, current_centroid, 5, rect_color, -1);

            // Mostrar el área del rectángulo cerca del centroide
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(2) << area_of_contour;
            std::string area_text = oss.str();
            cv::putText(out_color, area_text, cv::Point(Cx + 10, Cy), cv::FONT_HERSHEY_SIMPLEX, 0.6, rect_color, 2);

            rectangle_count++;
          }
        }
      }
      // Mostrar el número total de rectángulos válidos detectados
      std::string text = "Rectangles: " + std::to_string(rectangle_count);
      cv::putText(out_color, text, cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(0, 0, 255), 2);

      cv::imshow("Practica2", out_color);

    }
    break;
    
  }
  
  cv::waitKey(3);

  return CVGroup(out_color, out_depth, out_disparity, out_left_rect, out_right_rect,
    out_left_raw, out_right_raw, out_pointcloud);
}

} // namespace computer_vision
