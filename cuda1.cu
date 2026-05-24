#include <stdio.h>
#include <cuda_runtime.h>
#include <stdlib.h>
#include <math.h>

#define N 10
#define eps 0.001
#define MAX_ITER 10000

__global__ void addKernel(double* A, double* x, double* b, double* x_old)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    // Метод Якоби
    // x[i] = (b[i] - sum(a[i] * x[i])) / a[i], i!=i_nstead
    if (i >= N) return;
    double sum_ = 0;

    for (int idx = 0; idx < N; idx++) if (idx != i) sum_ += A[i * N + idx] * x_old[idx];
    if (A[i * N + i] != 0) x[i] = (b[i] - sum_) / A[i * N + i];
    else x[i] = 0;
}


int main() {

    // Генерация матрицы

    double* x = (double*)calloc(N, sizeof(double));
    double* b = (double*)calloc(N, sizeof(double));
    double* A = (double*)malloc(sizeof(double) * N * N);
    double* r = (double*)calloc(N, sizeof(double));
    double* x_old = (double*)calloc(N, sizeof(double));


    for (int i = 0; i < N; i++)
    {
        for (int j = 0; j < N; j++) {
            A[i * N + j] = rand() % 10;
        }
        b[i] = rand() % 100;
    }

    // Моя библиотека для работы с матрицей
    // print_matrix(A, N, N);

    // прежде чем работать с GPU, посмотрим информацию о device

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);

    printf("GPU: %s\n", prop.name);
    printf(" Максимальный размер блока по X: %d\n", prop.maxThreadsDim[0]);

    int threadsPerBlock_x = prop.maxThreadsDim[0];
    int blocksPerGrid_x = (N + threadsPerBlock_x - 1) / threadsPerBlock_x;

    // Выделение памяти на GPU
    // передаем адрес указателя на адрес массива
    double* cuda_A, * cuda_x, * cuda_b, * cuda_x_old;

    cudaMalloc(&cuda_x_old, sizeof(double) * N);
    cudaMemcpy(cuda_x_old, x_old, sizeof(double) * N, cudaMemcpyHostToDevice);

    cudaMalloc(&cuda_A, sizeof(double) * N * N);
    cudaMemcpy(cuda_A, A, sizeof(double) * N * N, cudaMemcpyHostToDevice);

    cudaMalloc(&cuda_x, sizeof(double) * N);
    cudaMemcpy(cuda_x, x, sizeof(double) * N, cudaMemcpyHostToDevice);

    cudaMalloc(&cuda_b, sizeof(double) * N);
    cudaMemcpy(cuda_b, b, sizeof(double) * N, cudaMemcpyHostToDevice);

    int iter = 0;
    double max_r = eps + 1;
    while (max_r > eps && iter < MAX_ITER)
    {
        max_r = 0;
        cudaMemcpy(cuda_x_old, x_old, sizeof(double) * N, cudaMemcpyHostToDevice);
        cudaMemcpy(cuda_x, x, sizeof(double) * N, cudaMemcpyHostToDevice);


        addKernel <<<blocksPerGrid_x, threadsPerBlock_x >>> (cuda_A, cuda_x, cuda_b, cuda_x_old);

        cudaDeviceSynchronize();

        cudaMemcpy(x, cuda_x, sizeof(double) * N, cudaMemcpyDeviceToHost);
        cudaMemcpy(x_old, cuda_x_old, sizeof(double) * N, cudaMemcpyDeviceToHost);

        for (int i = 0; i < N; i++)
        {
            r[i] = fabs(x[i] - x_old[i]);
            if (r[i] > max_r) max_r = r[i];
            x_old[i] = x[i];
        }

        iter++;
    }

    for (int i = 0; i < N; i++) printf("x[%d] = %lf\n", i, x[i]);


    return 0;
}