library(lattice)
library(lme4)       # library for implementing mixed effects models 
library(nlme)
library(lmerTest)
library(sjPlot)     # for plotting lmer and glmer mods
library(emmeans)    # for post-hoc tests
library(magrittr)   # needs to be run every time you start R and want to use %>%
library(dplyr)      # alternatively, this also loads %>%
library(ggplot2)

setwd("/Users/angelaradulescu/Dropbox/Radulescu Lab/Papers/VSVR/OpenMind_20251208_accepted/code/r_dataframes")

#### --------- ####
#### Figure 1  ####
#### --------- ####

#### Panel 1C - error analysis
data <- read.csv('error_by_type.csv')
data 

# Convert to factors
data$error_type <- as.factor(data$error_type)
data$simulation <- as.factor(data$simulation)

# Run simple t-test on model vs. human
t_test_result <- t.test(pct_error ~ simulation, data = data)
print(t_test_result)

# Fit the full model: simulation is a between-subjects factor, and error-type is a within-subjects factor
model <- lmer(data = data, formula = pct_error ~ simulation * error_type + (1|participant))
summary(model)
car::Anova(model, type = '3')

emm_fs <- emmeans(model, ~ error_type)
pairs(emm_fs)

#### --------- ####
#### Figure 5  ####
#### --------- ####

## Load data
ablation_data <- read.csv('ablation_performance_simulation.csv')
unique(ablation_data$feature_space)
unique(ablation_data$n_pcs)
unique(ablation_data$agent)
head(ablation_data,10)

# Set reference level for feature space 
ablation_data$feature_space <- factor(ablation_data$feature_space)                 
ablation_data$feature_space <- relevel(ablation_data$feature_space, ref = "vgg") 

# Set reference level for number of factors
ablation_data$n_pcs <- factor(ablation_data$n_pcs)
ablation_data$n_pcs <- relevel(ablation_data$n_pcs, ref = 7) 

#### Fit model for returns ####
emm_options(pbkrtest.limit = 168000, lmerTest.limit = 168000)

m1 <- lmer(data = ablation_data, formula = returns ~ feature_space * n_pcs + (1|agent))
summary(m1)
car::Anova(m1, type = '3')

# Plot marginal means
emm_fs <- emmeans(m1, ~ feature_space)
pairs(emm_fs)

emm_pc <- emmeans(m1, ~ n_pcs)
pairs(emm_pc)

emm_int <- emmeans(m1, ~ feature_space*n_pcs)
pairs(emm_int)

#### Fit model for fixations ####
m2 <- lmer(data = ablation_data, formula = fixations ~ feature_space * n_pcs + (1|agent))
summary(m2)
car::Anova(m2, type = '3')

# Plot marginal means
emm_fs <- emmeans(m2, ~ feature_space)
pairs(emm_fs)

emm_pc <- emmeans(m2, ~ n_pcs)
pairs(emm_pc)

emm_int <- emmeans(m2, ~ feature_space*n_pcs)
pairs(emm_int)

#### --------- ####
#### Figure 7C ####
#### --------- ####

# Load data
ablation_mc_data <- read.csv('ablation_model_comparison.csv')
unique(ablation_mc_data$pc)

# Set reference level for feature space 
ablation_mc_data$feature <- factor(ablation_mc_data$feature)                 
ablation_mc_data$feature <- relevel(ablation_mc_data$feature, ref = "VGG-19") 

# Set reference level for number of factors
ablation_mc_data$pc <- factor(ablation_mc_data$pc)
ablation_mc_data$pc <- relevel(ablation_mc_data$pc, ref = 5) 

#### Fit model for cross-entropy ####
m1 <- lmer(data = ablation_mc_data, formula = delta_cross_entropy ~ feature * pc + (1|participant))
summary(m1)
car::Anova(m1, type = '3')

# Plot marginal means
emm_fs <- emmeans(m1, ~ feature)
pairs(emm_fs)

emm_pc <- emmeans(m1, ~ pc)
pairs(emm_pc)

emm_int <- emmeans(m1, ~ feature*pc)
emm_int

# Pairwise contrasts between estimated marginal means (corrected)
pairs(emm_int)
pairwise_contrasts <- contrast(emm_int, method = "pairwise", by = c("pc"))
plot(pairwise_contrasts)

# Quick contrast check
emm_df <- as.data.frame(emm_int)
mean_a1 <- emm_df[emm_df$feature == "VGG-19" & emm_df$pc == "5", "emmean"]
mean_b2 <- emm_df[emm_df$feature == "Shape and color" & emm_df$pc == "3", "emmean"]
diff <- mean_a1 - mean_b2
print(diff)

# Manually supply contrast vector (uncorrected, planned contrast)
# Find the indices
idx_a <- which(emm_df$feature == "VGG-19" & emm_df$pc == "5")
idx_b <- which(emm_df$feature == "Shape and color" & emm_df$pc == "3")
# Inference 
contrast_vec <- rep(0, nrow(emm_df))
contrast_vec[idx_a] <- 1
contrast_vec[idx_b] <- -1
my_contrast <- contrast(emm_int, method = list("VGG5_vs_Shape3" = contrast_vec))
summary(my_contrast, infer = TRUE)   # show estimate, SE, t, df, p

#### --------- ####
#### Figure 8D ####
#### --------- ####

# Load data
transition_data <- read.csv('transition_structure_analysis.csv')
head(transition_data)

transition_data$Feature <- factor(transition_data$Feature)                 
transition_data$Feature <- relevel(transition_data$Feature, ref = "vgg") 

m1 <- lmer(data = transition_data, formula = Corr ~ Feature + (1|Scene))
summary(m1)
car::Anova(m1, type = '3')

emm_int <- emmeans(m1, ~ Feature)
pairs(emm_int)

#### --------- ####
#### Figure S1 ####
#### --------- ####

## Target x distractor 
data <- read.csv('distance_target_distractor.csv')
head(data, 10)

data$layer <- factor(data$layer)
data$layer <- relevel(data$layer, ref = 'fc2') # reference to classification layer

data$target <- factor(data$target)
data$target <- relevel(data$target, ref = '0') # reference to non-target

m1 <- lmer(data = data, formula = distance ~ target * layer + (1|participant))
summary(m1)
car::Anova(m1, type = '3')

emm_fs <- emmeans(m1, ~ layer)
pairs(emm_fs)

emm_fs <- emmeans(m1, ~ target)
pairs(emm_fs)

emm_int <- emmeans(m1, ~ target*layer)
pairs(emm_int)

## Fixated x non-fixated

data <- read.csv('distance_fixated_notfixated.csv')
head(data, 10)

data$layer <- factor(data$layer)
data$layer <- relevel(data$layer, ref = 'fc2') # reference to classification layer

data$was_fixated <- factor(data$was_fixated)
data$was_fixated <- relevel(data$was_fixated, ref = 'False') # reference to non-fixated

m2 <- lmer(data = data, formula = distance_to_target ~ was_fixated * layer + (1|participant))
summary(m2)
car::Anova(m2, type = '3')

emm_fs <- emmeans(m2, ~ layer)
pairs(emm_fs)

emm_fs <- emmeans(m2, ~ was_fixated)
pairs(emm_fs)

emm_int <- emmeans(m2, ~ was_fixated*layer)
pairs(emm_int)

#### --------- ####
#### Figure S7 ####
#### --------- ####

data <- read.csv('correct_by_room.csv')
head(data, 10)

#### Model without interaction ####
m1 <- lmer(data = data, formula = correct_new ~ real_data + room + (1|participant))
summary(m1)
car::Anova(m1, type = '3')

emmeans_real <- emmeans(m1, ~ real_data)
summary(emmeans_real)
plot(emmeans_real) # mean value of real data (true or false) for each group
pairwise_real <- pairs(emmeans_real) # performs pairwise comparisons between the levels of real data
summary(pairwise_real)

emmeans_room <- emmeans(m1, ~ room)
summary(emmeans_room)
plot(emmeans_room) # mean value of real data (true or false) for each group
pairwise_room <- pairs(emmeans_room) # performs pairwise comparisons between the levels of real data
summary(pairwise_room)

#### ------------------------- ####
#### Model with interaction    ####
m2 <- lmer(data = data, formula = correct_new ~ real_data * room + (1|participant))
summary(m2)
car::Anova(m2, type = '3')

# Model comparison
BIC(m1, m2)

# Examine interaction 
p <- pairs(emmeans(m2, ~ real_data | room)) # this gives the difference between real and artificial data for each room
print(p)

# Plot
options(repr.plot.width = 6, repr.plot.height = 6)
emmip(m2, real_data ~ room, CI = TRUE) + 
  theme_bw() +
  xlab("Room context") +
  ylab("Mean fraction correct \n (estimated)") +
  theme(
    axis.text = element_text(size = 10),                     # Axis tick labels font size
    axis.title.x = element_text(size = 15), 
    axis.title.y = element_text(size = 15), 
    axis.text.x = element_text(size = 12, angle = 90, hjust = 1),
    legend.position = "none",                    
    panel.grid.major = element_blank(),                       # Remove major grid lines
    panel.grid.minor = element_blank(),                        # Remove minor grid lines
    panel.border = element_blank(),            # Removes the box/spines
    axis.line = element_line(color = "black")  # Adds clean axes
  ) +
  ylim(0.5, 1) +
  scale_color_brewer(palette = "Set2")  # Set the line colors
ggsave("mixed_effects.png", width = 4, height = 4)  # Set width and height in inches

# Test whether rankings in correct are the same between human and model
emm <- emmeans(m2, ~ real_data | room)
pairs(emm, adjust = "none")

df <- as.data.frame(emm) %>% 
  group_by(real_data) 

model_df <- df %>% 
  filter(real_data == "False")

human_df <- df %>% 
  filter(real_data == "True")

model_rankings <- model_df['emmean']
mr <- model_rankings %>% pull(emmean)
human_rankings <- human_df['emmean']
hr <- human_rankings %>% pull(emmean)

# Kendall's correlation test: significant value means rankings are correlated
ktest <- cor.test(mr, hr, method = "kendall")
print(ktest$estimate)
print(ktest$p.value)
