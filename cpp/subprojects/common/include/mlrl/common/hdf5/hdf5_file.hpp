/*
 * @author Michael Rapp (michael.rapp.ml@gmail.com)
 */
#pragma once

#include "mlrl/common/hdf5/hdf5_group.hpp"

/**
 * Provides access to an HDF5 file.
 */
class Hdf5File final {
    private:

        Hdf5Handle handle_;

        explicit Hdf5File(Hdf5Handle&& handle);

    public:

        /**
         * Creates and returns an empty `Hdf5File` that can be written to.
         *
         * @return An object of type `Hdf5File` that has been created
         */
        static Hdf5File createInMemory();

        /**
         * Returns the root group of this file.
         *
         * @return An object of type `Hdf5Group` that provides access to the root group
         */
        Hdf5Group getRootGroup() const;
};
