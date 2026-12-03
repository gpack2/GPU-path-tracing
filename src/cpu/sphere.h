#ifndef SPHERE_H
#define SPHERE_H

#include "hittable.h"
#include "shared/sphere_intersection.h"

class sphere : public hittable {
    private:
        point3 center;
        double radius;
        shared_ptr<material> mat;
        
    public: 
        sphere(const point3& center, double radius, shared_ptr<material> mat)
          : center(center), radius(std::fmax(0,radius)), mat(mat) {}

        bool hit(const ray& r, interval ray_t, hit_record& rec) const override {
            if (!intersect_sphere(r, center, radius, ray_t.min, ray_t.max, rec.t)) {
                return false;
            }

            rec.p = r.at(rec.t);
            vec3 outward_normal = (rec.p - center) / radius;
            rec.set_face_normal(r, outward_normal);
            rec.mat = mat;

            return true;
        }
};

#endif
