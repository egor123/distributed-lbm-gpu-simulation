#pragma OPENCL EXTENSION cl_khr_fp64 : enable

__kernel void lbm_step(__global double *f_in, __global double *f_out,
                       __global const int *obstacles, const int nx,
                       const int ny, const double omega) {

  // map 2D grid coordinates to a 1d array idx
  int x = get_global_id(0);
  int y = get_global_id(1);
  int i = y * nx + x;

  // if this thread is an obstacle -> do nothing
  if (obstacles[i]) {
    return;
  }

  // D2Q9 lattice setup (2 dimensions, 9 directions)
  // e_i: velocity vectors (dx, dy)
  const int dx[] = {0, 1, 0, -1, 0, 1, -1, -1, 1};
  const int dy[] = {0, 0, 1, 0, -1, 1, 1, -1, -1};

  // w_i: lattice weights
  const double w[] = {4.0 / 9.0,  1.0 / 9.0,  1.0 / 9.0,  1.0 / 9.0, 1.0 / 9.0,
                      1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0};

  // density (rho) = sum of all distribution functions f_i
  // velocity (u) = avg velocity weighted by f_i
  double rho = 0.0f;
  double ux = 0.0f;
  double uy = 0.0f;
  for (int k = 0; k < 9; k++) {
    double f_val = f_in[i * 9 + k];
    rho += f_val;
    ux += (double)dx[k] * f_val;
    uy += (double)dy[k] * f_val;
  }
  ux /= rho;
  uy /= rho;

  // collision and streaming steps
  for (int k = 0; k < 9; k++) {
    // calculate equilibrium distribution (f_eq)
    // f_eq = w_i * rho * [1 + 3(e_i·u) + 4.5(e_i·u)^2 - 1.5(u·u)]
    double cu = 3.0f * (dx[k] * ux + dy[k] * uy); // e_i·u
    double feq =
        w[k] * rho * (1.0f + cu + 0.5f * cu * cu - 1.5f * (ux * ux + uy * uy));

    // BGK collision operator
    // f_new = f_in + omega * (f_eq - f_in)
    // relaxes current state based on relaxation freq (omega)
    double f_new = f_in[i * 9 + k] + omega * (feq - f_in[i * 9 + k]);

    // propagate to neighboring cells
    int next_x = (x + dx[k] + nx) % nx;
    int next_y = (y + dy[k] + ny) % ny;
    int next_i = next_y * nx + next_x;

    if (obstacles[next_i]) {
      // as neighbor is a wall, reverse direction
      int opposite[] = {0, 3, 4, 1, 2, 7, 8, 5, 6};
      f_out[i * 9 + opposite[k]] = f_new;
    } else {
      // normal output
      f_out[next_i * 9 + k] = f_new;
    }
  }
}