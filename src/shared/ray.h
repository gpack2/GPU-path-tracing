#ifndef RAY_H
#define RAY_H

#include "vec3.h"

class ray {
    private:
        point3 orig;
        vec3 dir;
    public:
        RT_HOST_DEVICE ray() {}
        RT_HOST_DEVICE ray(const point3& origin, const vec3& direction) : orig(origin), dir(direction) {}

        RT_HOST_DEVICE const point3& origin() const { return orig; }
        RT_HOST_DEVICE const vec3& direction() const { return dir; }

        RT_HOST_DEVICE point3 at(double t) const {
            return orig + t * dir;
        }
};

#endif
