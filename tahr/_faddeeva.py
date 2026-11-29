"""Real part of the Faddeeva function w(z), as used by the Voigt profile.

Vendored from ExoJAX 1.1.3 (``exojax.special.faddeeva.rewofz``, ``rewofzs2`` and
``exojax.special.erfcx.erfcx``), unchanged except for the module layout, so that tahr does not
depend on a particular ExoJAX release (later releases removed ``rewofzs2``). The arithmetic is
kept operation for operation, so results are bit-identical to ExoJAX 1.1.3 under the same JAX.

* :func:`rewofz`: Re w(x + iy) from Algorithm 916 (Zaghloul & Ali 2011), with a = 0.5 and
  ncut = 27 (ncut = 8 for Sigma1). Accurate in the Doppler core and near wings.
* :func:`rewofzs2`: the asymptotic representation for |z|^2 > 112 (Zaghloul 2018,
  arXiv:1806.01656), used in the far wings.
* :func:`erfcx`: the scaled complementary error function exp(x^2) erfc(x) (Shepherd &
  Laframboise 1981).

Original code: Copyright (c) 2021 Hajime Kawahara, released under the MIT License:

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import jit

__all__ = ["erfcx", "rewofz", "rewofzs2"]

an = jnp.array([0.5,  1.,  1.5,  2.,  2.5,  3.,  3.5,  4.,  4.5,  5., 5.5,  6.,
               6.5,  7.,  7.5,  8.,  8.5,  9.,  9.5, 10., 10.5, 11., 11.5, 12., 12.5, 13., 13.5])

a2n2 = jnp.array([0.25,   1.,   2.25,   4.,   6.25,   9.,  12.25, 16.,  20.25,  25.,  30.25,  36.,  42.25,
                 49., 56.25,  64.,  72.25,  81.,  90.25, 100., 110.25, 121., 132.25, 144., 156.25, 169., 182.25])


@jit
def erfcx(x):
    """Scaled complementary error function exp(x^2) erfc(x) (Shepherd & Laframboise 1981).

    Valid for x larger than about -9.3.
    """
    a = jnp.abs(x)
    q = (-a*(a-2.0)/(a+2.0)-2.0*((a-2.0)/(a+2.0)+1.0)+a) / \
        (a+2.0) + (a-2.0)/(a+2.0)
    p = (((((((((((5.92470169e-5*q+1.61224554e-4)*q-3.46481771e-4)*q-1.39681227e-3)*q+1.20588380e-3)*q+8.69014394e-3)
         * q-8.01387429e-3)*q-5.42122945e-2)*q+1.64048523e-1)*q-1.66031078e-1)*q-9.27637145e-2)*q+2.76978403e-1)

    q = (p+1.0)/(1.0+2.0*a)
    d = (p+1.0)-q*(1.0+2.0*a)
    f = 0.5*d/(a+0.5) + q
    f = jnp.where(x >= 0.0, f, 2.0*jnp.exp(x**2) - f)

    return f


@jit
def rewofz(x, y):
    """Re w(x + iy) from Algorithm 916 with a = 0.5 (valid for x < ncut/2)."""
    xy = x*y
    exx = jnp.exp(-x*x)
    f = exx*(erfcx(y)*jnp.cos(2.0*xy)+x*jnp.sin(xy)/jnp.pi*jnp.sinc(xy/jnp.pi))
    y2 = y*y
    Sigma23 = jnp.sum((jnp.exp(-(an+x)**2)+jnp.exp(-(an-x)**2))/(a2n2+y2))
    Sigma1 = exx*(7.78800786e-01/(0.25+y2)+3.67879450e-01/(1.+y2)+1.05399221e-01/(2.25+y2)+1.83156393e-02 /
                  (4.+y2)+1.93045416e-03/(6.25+y2)+1.23409802e-04/(9.+y2)+4.78511765e-06/(12.25+y2)+1.12535176e-07/(16.+y2))
    f = f + y/jnp.pi*(-jnp.cos(2.0*xy)*Sigma1 + 0.5*Sigma23)
    return f


@jit
def rewofzs2(x, y):
    """Re w(x + iy) from the asymptotic representation, for |z|^2 > 112 (Zaghloul 2018)."""
    z = x+y*(1j)
    a = 1.0/(2.0*z*z)
    q = (1j)/(z*jnp.sqrt(jnp.pi))*(1.0 + a*(1.0 + a*(3.0 + a*15.0)))
    return jnp.real(q)
