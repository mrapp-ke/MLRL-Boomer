/*
 * @author Michael Rapp (michael.rapp.ml@gmail.com)
 */
#pragma once

#include <cstdint>

/**
 * Takes ownership of an HDF5 object and closes it when it is destroyed.
 */
class Hdf5Handle final {
    public:

        /**
         * The type of an HDF5 object's unique identifier.
         */
        using Id = std::int64_t;

        /**
         * A pointer to a function of the HDF5 library that closes the HDF5 object with a specific id.
         */
        typedef int (*CloseFunction)(Id);

    private:

        Id id_;

        CloseFunction closeFunction_;

        void close() {
            if (id_ >= 0 && closeFunction_) {
                closeFunction_(id_);
            }

            id_ = -1;
            closeFunction_ = nullptr;
        }

    public:

        /**
         * @param id            The unique identifier of the HDF5 object to take ownership of
         * @param closeFunction A pointer to the function that should be used for closing the HDF5 object
         */
        Hdf5Handle(Id id, CloseFunction closeFunction) : id_(id), closeFunction_(closeFunction) {}

        /**
         * @param other A reference to an object of type `Hdf5Handle` that should be copied
         */
        Hdf5Handle(const Hdf5Handle& other) = delete;

        /**
         * @param other A reference to an object of type `Hdf5Handle` that should be moved
         */
        Hdf5Handle(Hdf5Handle&& other) : id_(other.id_), closeFunction_(other.closeFunction_) {
            other.id_ = -1;
            other.closeFunction_ = nullptr;
        }

        ~Hdf5Handle() {
            close();
        }

        /**
         * @param other A reference to an oject of type `Hdf5Handle` to be copied
         */
        Hdf5Handle& operator=(const Hdf5Handle& other) = delete;

        /**
         * Moves the ownership of an HDF5 object that is managed by another `Hdf5Handle` to this handle.
         *
         * @param other A reference to an object of type `Hdf5Handle` to take ownership from
         */
        Hdf5Handle& operator=(Hdf5Handle&& other) {
            if (this != &other) {
                close();
                id_ = other.id_;
                closeFunction_ = other.closeFunction_;
                other.id_ = -1;
                other.closeFunction_ = nullptr;
            }

            return *this;
        }

        /**
         * Returns the unique identifier of the HDF5 object that is managed by this handle.
         *
         * @return The unique identifier
         */
        Id get() const {
            return id_;
        }
};
