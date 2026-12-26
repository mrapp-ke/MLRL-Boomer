/*
 * @author Michael Rapp (michael.rapp.ml@gmail.com)
 */
#pragma once

#include "hdf5.h"
#include "mlrl/common/hdf5/hdf5_handle.hpp"

#include <string>
#include <utility>

/**
 * Provides access to a group in a HDF5 file. A group may contain other groups, datasets, and attributes.
 *
 * Paths of subgroups and datasets must be specified relative to the path of this group using "/" as a separator.
 */
class Hdf5Group final {
    private:

        Hdf5Handle handle_;

    public:

        /**
         * @param handle A reference to an object of type `Hdf5Handle` that should be owned by this object
         */
        explicit Hdf5Group(Hdf5Handle&& handle) : handle_(std::move(handle)) {}

        /**
         * Creates and returns a new group with a specific path. Intermediate groups are created if necessary.
         *
         * @param path  The path of the group to be created
         * @return      An object of type `Hdf5Group` that has been created
         */
        Hdf5Group create(const std::string& path) {
            Hdf5Handle propertyList(H5Pcreate(H5P_LINK_CREATE), &H5Pclose);

            if (H5Pset_create_intermediate_group(propertyList.get(), 1) < 0) {
                throw std::runtime_error("Failed to enable creation of intermediate HDF5 groups");
            }

            hid_t groupId = H5Gcreate2(handle_.get(), path.c_str(), propertyList.get(), H5P_DEFAULT, H5P_DEFAULT);

            if (groupId < 0) {
                throw std::runtime_error("Failed to create HDF5 group  \"" + path + "\"");
            }

            return Hdf5Group(Hdf5Handle(groupId, &H5Gclose));
        }
};
