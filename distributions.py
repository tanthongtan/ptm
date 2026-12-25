import torch
from lcdk import Logcdk
import torch.nn.functional as F
import torch.distributions as dist
import math

#initialization

class Initialization:

    def __init__(self, M, num_topic, num_tr, vocab_size, joint):
        self.M = M
        self.num_topic = num_topic
        self.num_tr = num_tr
        self.vocab_size = vocab_size
        self.joint = joint

    def get_initial_mu(self):
        return F.normalize(torch.randn(self.M, self.num_topic, self.vocab_size), p=2, dim=-1)

    def get_initial_pi_sphere(self, initial_alpha = 10.0):
        init_pi = dist.Dirichlet(torch.full((self.num_topic,), initial_alpha)).sample([self.M, self.num_tr])
        return self.joint.spherical_dirichlet.pi_to_pi_sphere(init_pi)

    def get_initial_kappa(self, initial_mrl = 0.5):
        random_mrl = torch.randn(self.M, self.num_topic) / 100 + initial_mrl
        random_mrl = random_mrl.clip(min=0.01, max=0.99)
        kappa_approx = (random_mrl * (self.vocab_size - random_mrl ** 2)) / (1 - random_mrl ** 2)
        return kappa_approx

    def get_initial_rho_rn(self, a=200, b=1):
        init_rho = dist.Beta(a, b).sample((self.M, self.num_tr))
        return torch.logit(init_rho)


#probability densities

def unnormalized_log_prob_beta_sigmoid_rho_rn(a, b, rho_rn):
    return a * F.logsigmoid(rho_rn) + b * F.logsigmoid(-rho_rn)

def log_prob_von_mises_fisher_single_datapoint(natural_param, X):
    logcdk = Logcdk.apply
    assert len(X.shape) == 1, "X has to be a single datapoint."
    dot = (natural_param * X.to_dense()).sum(dim = -1)
    return logcdk(natural_param.shape[-1], natural_param.norm(p=2, dim=-1)) + dot

def log_prob_vptm_likelihood(pi, kappa, mu, X):
    logcdk = Logcdk.apply

    M = mu.shape[0]
    vocab_size = mu.shape[-1]
    num_topic = mu.shape[-2]
    S = X.shape[0] // M
    
    topic_natural_params = kappa.unsqueeze(-1) * mu
    
    #get norm
    gram_matrix = torch.matmul(topic_natural_params, topic_natural_params.transpose(-2,-1))
    squared_norm = (torch.matmul(pi, gram_matrix) * pi).sum(dim=-1)
    norm = squared_norm ** 0.5

    #get dot
    doc_topic_matmul = torch.mm(X, topic_natural_params.transpose(-2,-1)
                                .reshape(vocab_size*M, num_topic))
    doc_topic_matmul = doc_topic_matmul.reshape(M, S, num_topic)
    dot = (pi * doc_topic_matmul).sum(dim=-1)
    return logcdk(mu.shape[-1], norm) + dot

def log_prob_sam_likelihood(pi, kappa, mu, X):
    M = mu.shape[0]
    vocab_size = mu.shape[-1]
    num_topic = mu.shape[-2]
    S = X.shape[0] // M
            
    #get norm
    gram_matrix = torch.matmul(mu, mu.transpose(-2,-1))
    squared_norm = (torch.matmul(pi, gram_matrix) * pi).sum(dim=-1)
    norm = squared_norm ** 0.5

    #get dot
    doc_topic_matmul = torch.mm(X, mu.transpose(-2,-1)
                                .reshape(vocab_size*M, num_topic))
    doc_topic_matmul = doc_topic_matmul.reshape(M, S, num_topic)
    dot = (pi * doc_topic_matmul).sum(dim=-1)
    return kappa * dot / norm

def log_prob_bvmfmix_likelihood(mu, kappa, pi, X):
    logcdk = Logcdk.apply

    M = mu.shape[0]
    vocab_size = mu.shape[-1]
    num_topic = mu.shape[-2]
    S = X.shape[0] // M

    topic_natural_params = kappa.unsqueeze(-1) * mu
    dot = torch.mm(X, topic_natural_params.transpose(-2,-1)
                   .reshape(vocab_size*M, num_topic))
    dot = dot.reshape(M, S, num_topic)
    
    log_norm = logcdk(mu.shape[-1], kappa)
    log_pi = torch.log(pi)
    return torch.logsumexp(log_pi.unsqueeze(-2) + log_norm.unsqueeze(-2) + dot, -1)

def log_prob_vmf_conjugate_prior(c, v, mu0, mu, kappa):
    logcdk = Logcdk.apply
    D = mu0.shape[-1]
    return v * logcdk(D, kappa) + c * kappa * (mu0 * mu).sum(dim=-1) + (D-1) * torch.log(kappa) 


class SphericalDirichletDistribution:

    def __init__(self, alpha):
        assert isinstance(alpha, float), "Alpha has to be a float scalar, we only support symmetric Dirichlets"
        assert alpha > 0, "Dirichlet alpha has to greater than 0"
        if alpha == 0.5:
            self.unnormalized_log_prob = self.unnormalized_log_prob_spherical_dirichlet
            self.pi_sphere_to_pi = lambda x : x ** 2
            self.pi_to_pi_sphere = lambda x : x ** 0.5
        elif alpha <= 1.0:
            self.unnormalized_log_prob = self.unnormalized_log_prob_power_spherical_dirichlet
            self.pi_sphere_to_pi = lambda x : (unnormalized_pi := x.abs() ** (1/alpha)) / unnormalized_pi.sum(dim=-1, keepdim=True)
            self.pi_to_pi_sphere = lambda x : F.normalize(x ** alpha, p=2, dim=-1) 
        elif alpha > 1.0:
            self.unnormalized_log_prob = self.unnormalized_log_prob_6th_power_spherical_dirichlet
            self.pi_sphere_to_pi = lambda x : (unnormalized_pi := x.abs() ** 6) / unnormalized_pi.sum(dim=-1, keepdim=True)
            self.pi_to_pi_sphere = lambda x : F.normalize(x ** (1/6), p=2, dim=-1) 
        self.alpha = alpha
        
    def unnormalized_log_prob_spherical_dirichlet(self, pi_sphere):
        return ((2*self.alpha-1)*torch.log(torch.abs(pi_sphere))).sum(dim=-1)

    def unnormalized_log_prob_power_spherical_dirichlet(self, pi_sphere):
        return -self.alpha * pi_sphere.shape[-1] * (pi_sphere.abs() ** (1/self.alpha)).sum(dim=-1).log()

    def unnormalized_log_prob_6th_power_spherical_dirichlet(self, pi_sphere):
            abs_pi_sphere = pi_sphere.abs()
            return (6*self.alpha-1) * abs_pi_sphere.log().sum(dim=-1) - self.alpha * pi_sphere.shape[-1] * (abs_pi_sphere ** 6).sum(dim=-1).log()


class JointDistribution:
       
    def get_unnormalized_log_prob(self, x, idx, beta=1):
        def unnormalized_log_prob(params):
            return self.unnormalized_log_prob_per_chain(params=params, x=x, idx=idx, beta=beta).sum()
        return unnormalized_log_prob
        


class SamJointDistribution(JointDistribution):
    
    def __init__(self, alpha, c0, mu0, kappa1, positive = False):
        self.c0 = c0
        self.mu0 = mu0
        self.kappa1 = kappa1
        self.positive = positive
        self.spherical_dirichlet = SphericalDirichletDistribution(alpha=alpha)
        
    def unnormalized_log_prob_per_chain(self, params, x, idx, beta=1):
        # pi part
        pi_sphere = params['pi_sphere']
        M = pi_sphere.shape[0]
        chain_indices = torch.arange(M, dtype=torch.long, device=pi_sphere.device).unsqueeze(-1)
        pi_sphere_chosen = pi_sphere[chain_indices, idx]
        pi_chosen = self.spherical_dirichlet.pi_sphere_to_pi(pi_sphere_chosen)

        scaling_factor = pi_sphere.shape[-2]/pi_sphere_chosen.shape[-2]

        mu = params['mu']
        if self.positive == True:
            mu = torch.abs(mu)

        return scaling_factor * (beta * log_prob_sam_likelihood(pi=pi_chosen, kappa=self.kappa1, mu=mu, X=x).sum(dim=-1) \
                + self.spherical_dirichlet.unnormalized_log_prob(pi_sphere_chosen).sum(dim=-1)) \
                + self.c0 * (self.mu0 * mu).sum(dim=-1).sum(dim=-1) 



class VptmJointDistribution(JointDistribution):

    def __init__(self, alpha, c, mu0, v, positive = False, a = 100, b = 1):        
        self.c = c
        self.mu0 = mu0
        self.v = v
        self.positive = positive
        self.spherical_dirichlet = SphericalDirichletDistribution(alpha=alpha)
        self.a = a
        self.b = b

    def unnormalized_log_prob_per_chain(self, params, x, idx, beta=1):
        # pi part
        pi_sphere = params['pi_sphere']
        M = pi_sphere.shape[0]
        chain_indices = torch.arange(M, dtype=torch.long, device=pi_sphere.device).unsqueeze(-1)
        pi_sphere_chosen = pi_sphere[chain_indices, idx]
        pi_chosen = self.spherical_dirichlet.pi_sphere_to_pi(pi_sphere_chosen)

        # rho part
        beta_prior = 0
        if 'rho_rn' in params:
            rho_rn = params['rho_rn']
            rho_rn_chosen = rho_rn[chain_indices, idx]
            rho_chosen = torch.sigmoid(rho_rn_chosen)
            pi_chosen *= rho_chosen.unsqueeze(-1)
            beta_prior = unnormalized_log_prob_beta_sigmoid_rho_rn(a=self.a, b=self.b, rho_rn=rho_rn_chosen).sum(dim=-1)

        scaling_factor = pi_sphere.shape[-2]/pi_sphere_chosen.shape[-2]

        #global parameters
        mu = params['mu']
        if self.positive == True:
            mu = torch.abs(mu)

        kappa = params['kappa']
        assert kappa.shape == mu.shape[:-1], f"Expected shape {mu.shape[:-1]}, got {kappa.shape}"
            
        return scaling_factor * (beta * log_prob_vptm_likelihood(pi=pi_chosen, kappa=kappa, mu=mu, X=x).sum(dim=-1) \
                + self.spherical_dirichlet.unnormalized_log_prob(pi_sphere_chosen).sum(dim=-1) \
                + beta_prior) \
                + log_prob_vmf_conjugate_prior(self.c, self.v, self.mu0, mu, kappa).sum(dim=-1) 


#pi given X mu kappa, for perplexity calculation
class VptmConditionalDistribution(JointDistribution):

    def __init__(self, kappa, mu, X, alpha, a=None, b=None):
        M = mu.shape[0]
        vocab_size = mu.shape[-1]
        num_topic = mu.shape[-2]
        S = X.shape[0]

        self.mu = mu
        
        topic_natural_params = kappa.unsqueeze(-1) * mu
        
        #get norm
        self.gram_matrix = torch.matmul(topic_natural_params, topic_natural_params.transpose(-2,-1))
    
        #get dot
        doc_topic_matmul = torch.mm(X, topic_natural_params.reshape(M*num_topic, vocab_size).T)
        self.doc_topic_matmul = doc_topic_matmul.reshape(S, M, num_topic).transpose(-3, -2)

        #same as in normal vptm
        self.spherical_dirichlet = SphericalDirichletDistribution(alpha=alpha)
        self.a = a
        self.b = b

    def unnormalized_log_prob_per_chain(self, params, x, idx, beta=1):
        # pi part
        pi_sphere = params['pi_sphere']
        pi = self.spherical_dirichlet.pi_sphere_to_pi(pi_sphere)

        # rho part
        beta_prior = 0
        if 'rho_rn' in params:
            rho_rn = params['rho_rn']
            rho = torch.sigmoid(rho_rn)
            pi *= rho.unsqueeze(-1)
            beta_prior = unnormalized_log_prob_beta_sigmoid_rho_rn(a=self.a, b=self.b, rho_rn=rho_rn).sum(dim=-1)
        
        return (beta * self.log_likelihood(pi=pi).sum(dim=-1) \
                + self.spherical_dirichlet.unnormalized_log_prob(pi_sphere).sum(dim=-1) \
                + beta_prior) 

    def log_likelihood(self, pi):
        logcdk = Logcdk.apply

        squared_norm = (torch.matmul(pi, self.gram_matrix) * pi).sum(dim=-1)
        norm = squared_norm ** 0.5

        dot = (pi * self.doc_topic_matmul).sum(dim=-1)

        return logcdk(self.mu.shape[-1], norm) + dot


                 
                
class BvmfmixJointDistribution(JointDistribution):
    
    def __init__(self, alpha, c, mu0, v, N):
        self.c = c
        self.mu0 = mu0
        self.v = v
        self.N = N
        self.spherical_dirichlet = SphericalDirichletDistribution(alpha=alpha)
        
    def unnormalized_log_prob_per_chain(self, params, x, idx, beta=1):
        pi_sphere = params['pi_sphere']
        pi = self.spherical_dirichlet.pi_sphere_to_pi(pi_sphere)
        assert pi.ndim == 2, "pi has to be a 2D array with shape [M, K]"

        scaling_factor = pi.shape[0] * self.N/x.shape[-2] 

        mu = params['mu']

        kappa = params['kappa']
        assert kappa.shape == mu.shape[:-1], f"Expected shape {mu.shape[:-1]}, got {kappa.shape}"

        return beta * scaling_factor * log_prob_bvmfmix_likelihood(mu, kappa, pi, x).sum(dim=-1) \
                + log_prob_vmf_conjugate_prior(self.c, self.v, self.mu0, mu, kappa).sum(dim=-1) \
                + self.spherical_dirichlet.unnormalized_log_prob(pi_sphere)
