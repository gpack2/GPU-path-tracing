#ifndef COLOR_H
#define COLOR_H

#include "vec3.h"

using color = vec3;

RT_HOST_DEVICE inline double linear_to_gamma(double linear_component)
{
    if (linear_component > 0)
        return std::sqrt(linear_component);

    return 0;
}

RT_HOST_DEVICE inline int color_to_byte(double linear_component) {
    return static_cast<int>(256.0 * std::fmin(linear_to_gamma(linear_component), 0.999));
}

void write_color(std::ostream& out, const color& pixel_color) {
    out << color_to_byte(pixel_color.x()) << ' '
        << color_to_byte(pixel_color.y()) << ' '
        << color_to_byte(pixel_color.z()) << '\n';
}

#endif
