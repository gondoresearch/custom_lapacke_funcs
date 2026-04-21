#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <complex.h>
#include <math.h>

/*
 * NOTE: we are using LAPACKE assuming matrices are row-major (rows are the
 * dominant dimension
 */
#include <lapacke.h>
#include <cblas.h>

// Gives an identity matrix.
void lapack_complex_identity(int dim, lapack_complex_double *IN) {
        for (int i = 0 ; i < dim ; i++) {
                for (int j = 0 ; j < dim ; j++) {
                         IN[i*dim + j] = i == j ? 1 + 0*I : 0 + 0*I ; 
                }
        }
}

/*
 * Prints a matrix of complex numbers with 8 maximum characters in length and 4
 * minimum characters. This is an attempt at some pretty-printing... The min 
 * and max numbers might be needed adjustment.
 */
void lapack_print_complex_double(int rows, int cols, lapack_complex_double *M) {
        for (int i = 0; i < rows; i++) {
                for (int j = 0; j < cols; j++) {
                        printf("(%12.4g + %12.4gi)  ",
                        creal(M[i*cols + j]),
                        cimag(M[i*cols + j]));
                }

                printf("\n");
        }
}

// Generates a complex array with random entries
lapack_complex_double* lapack_random_complex_array(int size) {
        lapack_complex_double *res = malloc(size * sizeof(complex));
        for (int i = 0 ; i < size ; i++) {
                res[i] = (float)rand() / (float)RAND_MAX + I*(float)rand() / (float)RAND_MAX;
        }
        return res;
}

// A wrapper for complex matrix inversion. Returns 1 if some issue, 0 if ok
int lapack_invert_complex_matrix(
        int size,
        lapack_complex_double *target,
        lapack_complex_double *inputmatrix) {
        // Get a copy because A will be changed by the routines
        memcpy( target, inputmatrix , size*size*sizeof(lapack_complex_double));
        
        int ipiv[size];  // Pivot indices
        int info;
       
        // Step 1: LU factorization
        info = LAPACKE_zgetrf(LAPACK_ROW_MAJOR, size, size, target, size, ipiv);
        if (info != 0) {
                 return 1;
        }
       
        // Step 2: matrix inversion
        info = LAPACKE_zgetri(LAPACK_ROW_MAJOR, size, target, size, ipiv);
        if (info != 0) {
                return 1;
        }
        return 0;
}

/*
 * Gets a block matrix from an input matrix to a target matrix, The target
 * matrix INCLUDES the given start indexes but EXCLUDES the end indexes.
 * The target matrix has size nrows,ncols; naturally, the target matrix
 * needs to have sizes (rowend-rowstart-1),(colend-colstart-1).
 */

void lapack_get_complex_matrix_range(
        int ncols,    // Number of columns of the original matrix
        int rowstart, // Index of the first row to be extracted
        int rowend,   // Index of the last row to be extracted (excluding!)
        int colstart, // Index of the first row to be extracted
        int colend,   // Index of the last row to be extracted (excluding!)
        lapack_complex_double *inputmatrix,
        lapack_complex_double *target
        ) {
        for (int i = 0 ; i < (rowend-rowstart) ; i++) {
                for (int j = 0 ; j < (colend-colstart) ; j++) {
                        target[i*(colend-colstart) + j] = inputmatrix[(rowstart + i)*ncols + j + colstart];
                }
       }
}

/*
 * Appends two complex matrices A and B vertically, as in "one on top of
 * the other", that is, C = [A B]^T.
 * The matrices A and B need to have the same number ncol of columns, and
 * the target matrix needs to have (nrA + nrB)*ncol elements.
*/

void lapack_append_complex_vertically(
        int ncols,    // Number of columns of the matrices
        int nrowA,    // Number of rows of A
        int nrowB,    // Number of rows of B
        lapack_complex_double *A,
        lapack_complex_double *B,
        lapack_complex_double *target
        ) {
        for (int j = 0; j < ncols ; j++) {
                for (int i = 0 ; i < nrowA + nrowB ; i++) {
                        target[i*ncols + j] = i < nrowA ? A[i*ncols + j] : B[(i-nrowA)*ncols + j];
                }
        }
}

/*
 * Appends two complex matrices A and B horizontally, as in "one next to 
 * the other", that is,  C = [A B].
 * The matrices A and B need to have the same number nrow of rows, and the
 * target matrix needs to have nrows*(ncolA + ncolB) elements.
*/
void lapack_append_complex_horizontally(
        int nrows,    // Number of columns of the matrices
        int ncolA,    // Number of rows of A
        int ncolB,    // Number of rows of B
        lapack_complex_double *A,
        lapack_complex_double *B,
        lapack_complex_double *target
        ) {
        for (int i = 0; i < nrows ; i++) {
                for (int j = 0 ; j < ncolA + ncolB; j++) {
                        target[i*(ncolA + ncolB) + j] = (j < ncolA ? A[i*ncolA + j] : B[i*ncolB + j - ncolA]);
                }
        }
}

/*
 * Calculates the complex square root of a complex number. Using Newton-
 * Raphson method. The method consists of: having an input x, we use the
 * iterations
 *         z[k+1] = z[k]/2 + x/(2*z[k]).
 * The relative error becomes
 *         relerr = z[k+1]/z[k] - 1 = 1/(2*z[k]^2) * (z[k]^2 - x)
 * and considering zk is next enough to sqrt(x) we make a first-order
 * approximation using taylor series of the func. 1 - x/a
 *         1 - x/a (approx)= x/a - 1
 * Using x = z[k]^2, a = x yields
 *         relerr (approx)= z[k]^2/x - 1
 * For a good enough initial start this converges quadratically, so half a
 * dozen iterations should achieve relative errors of 1e-10, 1e-12
 */
int lapack_zsqrt_nr(
        int maxiter,
        double reltol,
        lapack_complex_double init,
        lapack_complex_double *x,
        lapack_complex_double *target
        ) {
        lapack_complex_double zk = init;
        lapack_complex_double err = 0;
        for (int i = 0 ; i < maxiter ; i++) {
                zk = zk/2 + (*x)/(2*zk);
                err = 1 - (zk*zk)/(*x);
                if ( cabs(err) < reltol) {
                        *target = zk;
                        return 1;
                }
        }
        return 0;
}

/*
 * Given an array of size n, gives the matrix which diagonal entries are
 * the array values and all other entries are zero. The target matrix
 * must be n by n, that is, target needs to have n^2 entries.
 */
void lapack_diag_matrix(
        int n,
        lapack_complex_double *x,
        lapack_complex_double *target
        ) {
        for (int i = 0 ; i < n ; i++ ){
                for (int j = 0 ; j < n ; j++ ){
                        target[i*n + j] = (i == j ? x[i] : 0 + 0*I);
                }
        }
}

/*
 * Compiles the ''hadamard inner product''
 */
void lapack_hadamard_inner_prod(
        int n,
        lapack_complex_double *x,
        lapack_complex_double *y,
        lapack_complex_double *target
        ) {
        for (int i = 0 ; i < n ; i++ ) target[i] = x[i]*conj(y[i]);
}
