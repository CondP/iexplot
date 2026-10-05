
import numpy as np
from matplotlib.colors import ListedColormap

from iexplot.plotting import plot_1D, plot_2D, plot_dimage
from iexplot.utilities import _shortlist

from pyimagetool import tools, RegularDataArray
import pyimagetool.cmaps.CMap

from iexplot.IEX_pkg.supertools import supertools, save_ra
from iexplot.IEX_pkg.cubeslicer import cubeslicer



def imagetool_cmaps(key=None,**kwargs):
    """
    used to generate cmaps used by pyimagetool
    key = None => prints list of cmap names/keys
    **kwargs:
        ct_reverse
        ct_gamma

    usage:
        plt.imshow(img,cmap=imagetool_cmaps('cold_warm'))
    """
    kwargs.setdefault('ct_reverse',False)
    kwargs.setdefault('ct_gamma',1)

    Cmap = pyimagetool.cmaps.CMap()
    cmap_list = Cmap.update_cmap_list()
    if key == None:
        print('Available cmaps: ',cmap_list)
        return
    if key in cmap_list:
        dat=np.arange(1,2,1)
        dat = Cmap.load_ct(key,kwargs['ct_reverse'], kwargs['ct_gamma'])
        cmp = ListedColormap(dat/255)
        return cmp
    else:
        print(key,'is not a available cmap \n Available cmaps: ',cmap_list)
        return


def pynData_to_ra(d):
    """
    converts a pynData object into a imagetool.RegularDataArray
    """
    
    if len(d.data.shape)==2:
        dataArray = d.data.transpose(1,0)
        scaleArray = (d.scale['x'],d.scale['y'])
        unitArray = (d.unit['x'],d.unit['y'])
        delta = (scaleArray[0][1]-scaleArray[0][0],scaleArray[1][1]-scaleArray[1][0])
        coord_min = [scaleArray[0][0],scaleArray[1][1]]

    elif len(d.data.shape)==3:
        dataArray = d.data.transpose(1,0,2)
        scaleArray = (d.scale['x'],d.scale['y'],d.scale['z'])
        unitArray = (d.unit['x'],d.unit['y'],d.unit['z'])
        delta = (scaleArray[0][1]-scaleArray[0][0],scaleArray[1][1]-scaleArray[1][0],scaleArray[2][1]-scaleArray[2][0])
        coord_min = [scaleArray[0][0],scaleArray[1][0],scaleArray[2][0]]
    else:
        print("don't yet know how to deal with data of shape"+str(d.data.shape))
    
    ra = RegularDataArray(dataArray, delta = delta, coord_min = coord_min, dims = unitArray)

    return ra

def tools_plot_inline(IT_num, plot_name,**kwargs):
        """
        extract data from an individual plot in imagetool
        
        TOOL: an instance of imagetool_wrapper.TOOLS
        IT_num = imagetool window number
                
        plot_name = 
                    'prof_h' => Intensity vs x 
                    'prof_v' => Intensity vs y 
                    'prof_d' => Intensity vs z
                    'img_main' => Intensity(x,y) 
                    'img_v' => Intensity(z,y) 
                    'img_h' => Intensity(x,z) 

        **kwargs:
            cmap = 'viridis' (default)
            image_profiles = False (default),
                            True to include line profiles in images 
        """
        kwargs.setdefault('cmap','viridis')
        kwargs.setdefault('image_profiles',False)

    
        it = tools.obj(IT_num)

        img, cursor_info, dim_y, dim_x = tools.export( IT_num, plot_name)
        

        if 'img' in plot_name:
            if kwargs['image_profiles']:
                plot_dimage(img.data.T,img.axes[::-1],(it.data.dims[dim_x],it.data.dims[dim_y]),cmap = kwargs['cmap'])
            else:
                plot_2D(img.data.T,img.axes[::-1],(it.data.dims[dim_x],it.data.dims[dim_y]),cmap = kwargs['cmap'])
        elif 'prof' in plot_name:
            plot_1D(img[0],img[1],xlabel=it.data.dims[dim_x],ylabel = dim_y, **kwargs)


# friendly plot names (as used by tools_plot_inline / tools.export) mapped to
# the raw ImageTool.get() keys, so the exporters below accept either spelling.
_TOOLS_PLOT_ALIASES = {
    'img_main': 'xy', 'img_v': 'zy', 'img_h': 'xz',
    'prof_h': 'x',    'prof_v': 'y', 'prof_d': 'z',
}


def tools_get(IT_num, plot='img_main'):
    """
    Return one plot of a native pyimagetool ImageTool window with its scales
    attached (the data + scales analogue of tools_plot_inline).

    IT_num = imagetool window number
    plot = friendly name ('img_main','img_v','img_h','prof_h','prof_v','prof_d')
           or a raw ImageTool.get() key ('xy','zy','xz','x','y','z').

    Returns a RegularDataArray for images (use .data / .axes / .dims) or an
    (x, y) tuple for line profiles.
    """
    key = _TOOLS_PLOT_ALIASES.get(plot, plot)
    return tools.obj(IT_num).get(key)


def tools_save(IT_num, path, plot='img_main'):
    """
    Save one plot of a native ImageTool window - data + scales together - to a
    .npz archive, so a 2-D plot round-trips without the GUI.

    IT_num = imagetool window number
    path = output path ('.npz' appended if missing)
    plot = see tools_get() for valid names (default 'img_main').
           Pass 'cube' to save the whole processed cube instead of one plot
           (equivalent to tools_save_cube, which also records the transforms).

    File layout (see save_ra): 'data', 'axis0'..'axisN', 'dims'. Reload with:
        d = np.load(path); img = d['data']; x = d['axis0']; y = d['axis1']
    """
    if _TOOLS_PLOT_ALIASES.get(plot, plot) == 'cube':
        return tools_save_cube(IT_num, path)
    return save_ra(tools_get(IT_num, plot), path)


def tools_get_cube(IT_num):
    """
    Return the WHOLE processed cube of an ImageTool window - every transform
    applied (downsample, normalize, rotate, offset, axis order) - as a
    RegularDataArray in display axis order.

    Contrast with tools_get(), which returns a single 2-D image or 1-D profile.

    IT_num = imagetool window number

    Use .data / .axes / .dims; it is a copy, so editing it will not disturb the
    window. tools.obj(IT_num).transform_info() reports which transforms are on.
    """
    return tools.obj(IT_num).get_cube()


def tools_save_cube(IT_num, path):
    """
    Save the WHOLE processed cube of an ImageTool window - every transform
    applied - to a .npz archive, together with its coordinate scales and a
    record of the transform pipeline.

    IT_num = imagetool window number
    path = output path ('.npz' appended if missing)

    File layout: 'data' (N-d), 'axis0'..'axisN-1', 'dims', 'transforms'
    (a JSON string). Reload with:
        d = np.load(path)
        cube = d['data']; dims = d['dims']
        axes = [d['axis%d' % i] for i in range(cube.ndim)]
        import json; how = json.loads(str(d['transforms']))
    """
    written = tools.obj(IT_num).export_cube(path)
    print('saved ' + written)
    return written


class Plot_IT:
    """
    adds EA plotting methods to IEXnData class
    """
    def __init__(self):
        pass

    def it_mda(self, scanNum, detNum):
        """
        plot 2D mda data in imagetool

        scanNum = scan number to plot
        type = int

        detNum = detector number to plot
        type = int

        """
        #info 

        dataArray = self.mda[scanNum].det[detNum].data
        x = self.mda[scanNum].posx[0].data[0]
        y = self.mda[scanNum].posy[0].data
        x_label = self.mda[scanNum].posx[0].unit['x']
        y_label = self.mda[scanNum].posy[0].unit['y']
        delta = [y[1]-y[0],x[1]-x[0]]
        coord_min = [y[0],x[0]]
        unitArray = [y_label,x_label]
        #transposing data so looks the same in imagetool as it does in the plotting 
        ra = RegularDataArray(dataArray.T, delta = delta, coord_min = coord_min, dims = unitArray) 
        tools.new(ra)

    """
    def it_mdaEA(self, *scanNums, **kwargs)
        '''
        stack and plot 3D mda EA data in imagetool
        
        self = IEXdata object
        
        *scanNums = scanNum if volume is a single Fermi map scan
            = start, stop, countby for series of mda scans    
            
        
        kwargs:
            E_unit = KE or BE
            ang_offset = angle offset
            y_scale = k or angle
            EAnum = (start,stop,countby) => to plot a subset of EA scans
            EDConly = False (default) to stack the full image
                    = True to stack just the 1D EDCs
            find_E_offset   = False (default), does not offset data
                            = True, will apply offset
            E_offset = energy offset, can be array or single float (default = 0.0)
            fit_type = fitting function used to calculate offset, 'step' or 'Voigt'
            fit_xrange = subrange to apply fitting function over
        
        ☃    
        '''

        kwargs.setdefault('E_unit','KE')
        kwargs.setdefault('find_E_offset',False)
        kwargs.setdefault('E_offset',0.0)
        kwargs.setdefault('fit_type','step')
        kwargs.setdefault('ang_offset',0.0)
        kwargs.setdefault('kmap',False)
        kwargs.setdefault('EAnum',(1,np.inf))
        #kwargs.setdefault('EDConly', False)
        kwargs.setdefault('fit_xrange', [-np.inf,np.inf])
        kwargs.setdefault('debug', False)

        scanNumlist=_shortlist(*scanNums,llist=list(self.mda.keys()),**kwargs)


        EA_list, stack_scale = PlotEA.make_EA_list(self, scanNumlist, **kwargs)
        

        if kwargs['debug']:
            print('EA list:',EA_list)

        if kwargs['find_E_offset']:
            E_offset = find_EF_offset(EA_list, E_unit = kwargs['E_unit'], fit_type = kwargs['fit_type'], xrange = kwargs['fit_xrange'])
        else: 
            E_offset = kwargs['E_offset']

            
        hv_list = []
        for EA in EA_list:
            hv_list.append(EA.hv)
        hv_array = np.array(hv_list)
        
        #adjusting angle scaling
        for EA in EA_list:
            EA.scaleAngle(kwargs['ang_offset'])
        
        if len(EA_list) == 0:
            d = EA_list[0] ### this is nonsense
        else:
            if kwargs['kmap']:
                d = kmapping_stack(EA_list, E_unit = kwargs['E_unit'], KE_offset = -E_offset, debug = kwargs['debug'])
            else:
                d = _stack_mdaEA_from_list(EA_list,stack_scale, E_unit = kwargs['E_unit'], E_offset = -E_offset, debug = kwargs['debug'])
        
        if kwargs['E_unit'] == 'BE':
            d.unit['x'] = 'Binding Energy (ev)'
        
        tools.new(d)"""

# import numpy as np
# from time import sleep

# from iexplot.pynData.pynData_ARPES import kmapping_stack
# from iexplot.utilities import _shortlist
# from iexplot.fitting import find_EF_offset
# from iexplot.iexplot_EA import PLOT_EA, _stack_mdaEA_from_list


# def it_mdaEA_kitchen_sink(self, *scanNums, **kwargs):
#     """
#     stack and plot 3D mda EA data in imagetool
    
#     *scanNums = scanNum if volume is a single Fermi map scan
#         = start, stop, countby for series of mda scans    
        
    
#     kwargs:
#         E_unit = KE or BE
#         ang_offset = angle offset
#         y_scale = k or angle
#         EAnum = (start,stop,countby) => to plot a subset of EA scans
#         EDConly = False (default) to stack the full image
#                 = True to stack just the 1D EDCs
#         find_E_offset   = False (default), does not offset data
#                         = True, will apply offset
#         E_offset = energy offset, can be array or single float (default = 0.0)
#         fit_type = fitting function used to calculate offset, 'step' or 'Voigt'
#         fit_xrange = subrange to apply fitting function over
    
#     ☃    
#     """

#     kwargs.setdefault('E_unit','KE')
#     kwargs.setdefault('find_E_offset',False)
#     kwargs.setdefault('E_offset',0.0)
#     kwargs.setdefault('fit_type','step')
#     kwargs.setdefault('ang_offset',0.0)
#     kwargs.setdefault('kmap',False)
#     kwargs.setdefault('EAnum',(1,np.inf))
#     #kwargs.setdefault('EDConly', False)
#     kwargs.setdefault('fit_xrange', [-np.inf,np.inf])
#     kwargs.setdefault('debug', False)

#     scanNumlist=_shortlist(*scanNums,llist=list(self.mda.keys()),**kwargs)


#     EA_list, stack_scale = PLOT_EA.make_EA_list(self, scanNumlist, **kwargs)
    

#     if kwargs['debug']:
#         print('EA list:',EA_list)

#     if kwargs['find_E_offset']:
#         E_offset = find_EF_offset(EA_list, E_unit = kwargs['E_unit'], fit_type = kwargs['fit_type'], xrange = kwargs['fit_xrange'])
#     else: 
#         E_offset = kwargs['E_offset']

        
#     hv_list = []
#     for EA in EA_list:
#         hv_list.append(EA.hv)
#     hv_array = np.array(hv_list)
    
#     #adjusting angle scaling
#     for EA in EA_list:
#         EA.scaleAngle(kwargs['ang_offset'])
    
#     if len(EA_list) == 0:
#         d = EA_list[0] ### this is nonsense
#     else:
#         if kwargs['kmap']:
#             d = kmapping_stack(EA_list, E_unit = kwargs['E_unit'], KE_offset = -E_offset, debug = kwargs['debug'])
#         else:
#             d = _stack_mdaEA_from_list(EA_list,stack_scale, E_unit = kwargs['E_unit'], E_offset = -E_offset, debug = kwargs['debug'])
    
#     if kwargs['E_unit'] == 'BE':
#         d.unit['x'] = 'Binding Energy (ev)'
    
#     tools.new(d) 

# def it_video(it_name, video_fname,fps,image_folder_path, it_dict = it_dict, **kwargs):
#     '''
#     Automatically sweeps cursors and creates a video of an imagetool window
    
#     By default, will sweep over 10 points
    
#     it_name = str, name of it window in it_dict
    
#     **kwargs:
#         step_size = 5 (default), sweep will use number_of_points to determine step size
#                         int to manually set the spacing between frames
#     '''
    
#     ### should be updated and moved into the code ###
    
    
#     kwargs.setdefault('step_size',5)

        
#     it_address = it_dict[it_name]['address']
#     tool = return_object_from_memory(it_address)
#     window = tool.pg_win
    
#     #select last axis
#     try:
#         sweep_axis = tool.data.axes[2]
#     except:
#         sweep_axis = tool.data.axes[1]
    
    
#     sweep_indices = []
#     length = len(sweep_axis)
    
#     if type(kwargs['step_size']) == int:
#         index = 0
#         while index < length:
#             sweep_indices.append(index)
#             index += kwargs['step_size'] 
#     else:
#         print('Not a valid step size, must be int')
    
#     image_filename_list = []
    
#     #update and save IT window
#     for i in sweep_indices:
#         it_update_linked(it_dict[it_name], c_z = sweep_axis[i])    
        
#         image = window.grab(window.rect())
#         filename = it_dict[it_name]['tool_name']+'_'+str(i)+'.png'
#         image.save(filename)
#         image_filename_list.append(filename)
    
#     #make video
#     make_video(video_fname,fps,image_filename_list,image_folder_path,**kwargs)

    