import numpy as np
import pandas as pd

class State:
    def __init__(self,F,J,is_terminal=False):
        """
        Defines a state of the metaMDP
        """
        self.F = F #matrix of mean values for each object and feature
        self.J = J #matrix of corresponding precisions. Note that this is not a precision matrix,
        #since it is not square and we assume each object/feature to be independent
        self.is_terminal = is_terminal #boolean which indicates whether the state is terminal (i.e., the user has decide to terminate)
        
class Action:
    """
    Defines an action of the metaMDP
    """
    def __init__(self,go,gf,terminate=False):
        self.go = go #attention filter over objects
        self.gf = gf #attention filter over features
        self.terminate = terminate #Boolean which indicates if the user decides to stop fixating

def get_posterior_itrue(s,latent,m):
    """
    Helper function which computes the posterior over object identity given a user's belief state
    Can be used for action selection or reward."""

    L = np.sum(np.log(1+s.J/m.Jtrue)/2+1/(1/s.J+1/m.Jtrue)/2*s.F**2-s.J/2*(s.F-latent.ftarget[None,:])**2,axis=1)
    #For a derivation of this formula, see the quip or overleaf documentation
    p = np.exp(L-np.max(L))
    p[latent.Nvalid:] = 0
    # Set posterior of occluded objects to 0.
    p[np.where(latent.occluded)[0]] = 0
    #We subtract the max to avoid numerical overflows in the exponential
    return p/np.sum(p) #and return a normalized probability vector

class Latent:
    """
    A latent is a combination of all the information that the agent has either no
    access to, or only selective access. Specifically, the agent does not know
    Ftrue or itrue, but it does know ftarget
    """
    def __init__(self,Ftrue,itrue,object_locs,object_locs_pixels,occluded,Nvalid):
        self.Ftrue = Ftrue # the true value of each feature of each object
        self.itrue = itrue # the true identity of the target
        self.ftarget = self.Ftrue[self.itrue,:] #the feature vector of the target
        self.object_locs = object_locs
        self.object_locs_pixels = object_locs_pixels
        self.occluded = occluded
        self.Nvalid = Nvalid

class MetaMDP:
    """
    The main class which instantiates the meta-MDP with given parameters

    No: Number of objects
    Nf: Number of features
    jtrue: precision of the distribution from which the true feature values will be drawn
    precision_cost: 
    """
    def __init__(self,params):

        self.No = params['No']
        self.Nf = params['Nf']
        self.jtrue = params['jtrue']
        self.cost_param_function = params['cost_param_function']
        self.fixed_scene = params['fixed_scene']
        self.scene = params['scene']
        self.features = params['features']
        self.params = params
        self.scale_go = params['scale_go']
        self.Jinit = params['Jinit']

        if 'feature_space_direc' in params:
            self.feature_space = pd.read_csv(params['feature_space_direc'] + '/metamdp_feature_space.csv')
            n = np.sqrt((self.feature_space.loc[self.feature_space['object']!='Pad',['x','y','z']]**2).sum(axis='columns'))
            self.feature_space.loc[self.feature_space['object']!='Pad',['x','y','z']] = self.feature_space.loc[self.feature_space['object']!='Pad',['x','y','z']].div(n,axis=0)
            self.all_scenes, self.all_latents = self.get_all_latents()
        
        self.Jtrue = np.full([self.No,self.Nf],fill_value=self.jtrue)

    def too_similar(self,object1,object2):
        return (object1==object2 or 
                    (object1.startswith('Book') and object2.startswith('Book')) or 
                    (object1.startswith('Block') and object2.startswith('Block')) or 
                    (object1.startswith('Magazine') and object2.startswith('Magazine')) or 
                    (object1.startswith('Fork') and object2.startswith('Fork')) or 
                    (object1.startswith('Milk Carton') and object2.startswith('Milk Carton')) or 
                    (object1.startswith('Cup') and object2.startswith('Cup')) or 
                    (object1.startswith('Picture') and object2.startswith('Picture')) or 
                    ('Shoe' in object1 and 'Shoe' in object2))


    def get_all_latents_in_scene(self,scene):
        
        feature_space_scene = self.feature_space[self.feature_space['scene'] == scene]
        
        ## Get object locations and features for this scene
        
        # Locations.
        # object_locations = feature_space_scene[['x_pos_pixel_360', 'y_pos_pixel_360']].values
        object_locations = feature_space_scene[['x', 'y', 'z']].values
        object_locations_pixels = feature_space_scene[['x_pos_pixel_360', 'y_pos_pixel_360']].values
    
        if (self.features == 'vgg'): 
            scene_features = feature_space_scene[['vgg_block5_pool_' + str(i+1) for i in np.arange(self.Nf)]].values
        elif (self.features == 'shape_color'):
            scene_features = feature_space_scene[['shape_' + str(int(i+1)) for i in np.arange(self.Nf/2)] + ['color_' + str(int(i+1)) for i in np.arange(self.Nf/2)]].values
        elif (self.features == 'shape'): 
            scene_features = feature_space_scene[['shape_' + str(i+1) for i in np.arange(self.Nf)]].values
        elif (self.features == 'color'): 
            scene_features = feature_space_scene[['color_' + str(i+1) for i in np.arange(self.Nf)]].values
        
        # Occlusion tags.   
        occluded = feature_space_scene['occluded'].values
        
        # Object labels.
        objects = feature_space_scene['object'].values

        ## Get number of valid objects.
        Nvalid = len(feature_space_scene[feature_space_scene['object'] != 'Pad'])
        
        ## Check valid targets.
        is_valid_target = np.full(Nvalid,fill_value=True)
        for i in range(Nvalid):
                if is_valid_target[i]:
                        for j in range(i+1,Nvalid):
                                if self.too_similar(objects[i],objects[j]):
                                        is_valid_target[i] = False
                                        is_valid_target[j] = False
        
        ## Make sure target can't be an occluded object.
        is_valid_target = np.logical_and(is_valid_target,occluded[:Nvalid]==0)
        #print(scene,'number of valid targets')
        #print(np.sum(is_valid_target))

        ## Make scene features for all valid targets.
        L = [Latent(scene_features, itrue = i, object_locs = object_locations, object_locs_pixels = object_locations_pixels, occluded = occluded, Nvalid = Nvalid) 
                        for i in np.nonzero(is_valid_target)[0]]

        return L 

    def get_all_latents(self):
        
        # Get all scenes.
        all_scenes = pd.unique(self.feature_space['scene'])
        all_latents = [self.get_all_latents_in_scene(scene) for scene in all_scenes]

        return all_scenes, all_latents

    def get_latent(self):
        """
        Creates a latent (meaning Ftrue, itrue and ftarget), which the correct sizes and precision
        """

        ## Was a feature space provided?
        # If not, initialize randomly. 
        if 'feature_space_direc' not in self.params:
            return Latent(np.random.normal(size = [self.No,self.Nf],scale = 1/np.sqrt(self.Jtrue)),
                            itrue = np.random.choice(self.No),object_locs = np.random.uniform(size=[self.No,3],low=0,high=[8192,4096]),Nvalid=self.No)#todo: make object_locs a random unit vector
        # Otherwise, use provided features.
        else: 
            # Was the scene specified?
            if self.fixed_scene == 1:  
                # Use specified scene. 
                i = np.nonzero(self.all_scenes == self.scene)[0][0];
                # Use actual target.
                j = 0 
            else: 
                # Select a random scene.
                i = np.random.choice(len(self.all_latents))
                #print(i,len(self.all_latents[i]))
                # Select a random target. 
                j = np.random.choice(len(self.all_latents[i]))
                # print(i,j)

        return self.all_latents[i][j]
        
    def get_initial_state(self):
        """
        Returns a the initial belief state
        """
        
        # return State(np.full([self.No,self.Nf],fill_value=0),np.full([self.No,self.Nf],fill_value=0.01))
        return State(np.random.normal(0, self.Jinit, size=[self.No,self.Nf]),np.full([self.No,self.Nf],fill_value=self.Jinit))
        #the Jinit precision is necessary to calculate reward when the agent
        #decides to terminate as its first action. This does imply a small
        #approximation to the metaMDP defined in the quip/overleaf

    def set_cost_params(self):
        self.cost_params = self.cost_param_function()
        
    def get_observation(self,Jmeas,latent):
        """
        Returns a observation/sample of the feature values of object in the environment
        (not to be confused with observations as used in the tensorflow terminology),
        with precision Jmeas for each entry.

        Note: this does not return a normal distributed around Ftrue with precision Jmeas,
        but instead a normal around Ftrue*Jmeas with precision 1/Jmeas.
        This simplifies future calculations and avoids numerical errors when Jmeas ->0
        """
        return np.random.normal(latent.Ftrue*Jmeas,scale = np.sqrt(Jmeas))

    def transition(self,s,a,latent,incurred_penalties):

        if np.any(np.isnan(s.J)) or np.any(s.J<0):
            print("Out of bounds error: J=",s.J)
        if a.terminate or incurred_penalties>1:
            # reward = np.max(get_posterior_itrue(s,latent,self))
            reward = 1 if np.argmax(get_posterior_itrue(s,latent,self))==latent.itrue else 0
            return State(None,None,True),reward
            #when the user terminates, they receive reward proportional to the expected probability correct
        else:
            Jmeas = a.go[:,None]*a.gf[None,:] #the precision matrix is an outer product
            X_times_J = self.get_observation(Jmeas,latent)
            #Once again, note that get_observation does not return a smaple of X, but a sample of X*J
            penalty = self.cost_params[0]+self.cost_params[1]*np.mean(Jmeas[:latent.Nvalid,:])
            return State((s.F*s.J + X_times_J)/(s.J+Jmeas),s.J+Jmeas,False),-penalty
            #these lines implement Bayesian cue combination
