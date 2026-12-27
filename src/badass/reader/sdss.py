from astropy import constants as ac
import astropy.units as u
import numpy as np

from spark.utils import to_rest

from badass.reader import BadassReader

class SDSSReader(BadassReader):
	flux_norm = 1e-17

	@classmethod
	def get_inst_disp(cls, ctx):

		if not hasattr(ctx.source, 'disp'):
			raise Exception('Could not find dispersion in SDSS file')

		frac = ctx.obs_wave[1]/ctx.obs_wave[0] # Constant lambda fraction per pixel
		dlam_gal = (frac - 1)*ctx.obs_wave # Size of every pixel in Angstrom
		return to_rest(ctx.source.disp*dlam_gal, z=ctx.source.target.z)


	@classmethod
	def get_velscale(cls, ctx):
		frac = ctx.obs_wave[1]/ctx.obs_wave[0] # Constant lambda fraction per pixel
		return np.log(frac) * ac.c.to(u.km/u.s).value

BadassReader._registry['sdss'] = SDSSReader
