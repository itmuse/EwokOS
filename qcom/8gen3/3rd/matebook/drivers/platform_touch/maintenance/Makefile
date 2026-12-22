# Run from platform_touch. No install or activation target.
include Makefile
ONCE = $(ARCH)/maintenance
.PHONY: once once-test
once: $(ONCE)/gk_once

$(ONCE)/gk_profile.inc: maintenance/gk_ssh.rd
	@mkdir -p $(@D)
	@sed 's/^/"/;s/$$/\\n"/' $< > $@

$(ONCE)/gk_once.o: maintenance/gk_once.c $(ONCE)/gk_profile.inc
	$(CC) $(CFLAGS) -I$(ONCE) -Werror=implicit-function-declaration -c $< -o $@

$(ONCE)/gk_once: $(ONCE)/gk_once.o $(BUILD_DIR)/lib/libewoksys.a
	$(LD) -Ttext=100 $< -o $@ -L$(BUILD_DIR)/lib $(EWOK_LIBC)

once-test: $(ONCE)/gk_profile.inc
	cc -Wall -Wextra -Werror -I$(ONCE) maintenance/test_once.c -o $(ONCE)/test_once
	$(ONCE)/test_once

.PHONY: trial trial-test
trial: $(ONCE)/gk_trial

$(ONCE)/gk_trial_profile.inc: maintenance/gk_trial.rd maintenance/trial_profile.py
	@mkdir -p $(@D)
	python3 maintenance/trial_profile.py $@

$(ONCE)/gk_trial.o: maintenance/gk_once.c $(ONCE)/gk_trial_profile.inc
	$(CC) $(CFLAGS) -DGK_TRIAL -I$(ONCE) -Werror=implicit-function-declaration -c $< -o $@

$(ONCE)/gk_trial: $(ONCE)/gk_trial.o $(BUILD_DIR)/lib/libewoksys.a
	$(LD) -Ttext=100 $< -o $@ -L$(BUILD_DIR)/lib $(EWOK_LIBC)

trial-test: $(ONCE)/gk_trial_profile.inc
	cc -Wall -Wextra -Werror -DGK_TRIAL -I$(ONCE) maintenance/test_once.c -o $(ONCE)/test_trial
	$(ONCE)/test_trial

.PHONY: trial2 trial2-test
trial2: $(ONCE)/gk_trial2

$(ONCE)/gk_trial2_profile.inc: maintenance/gk_trial2.rd maintenance/trial_profile.py
	@mkdir -p $(@D)
	python3 maintenance/trial_profile.py $@ manual

$(ONCE)/gk_trial2.o: maintenance/gk_once.c $(ONCE)/gk_trial2_profile.inc
	$(CC) $(CFLAGS) -DGK_TRIAL2 -I$(ONCE) -Werror=implicit-function-declaration -c $< -o $@

$(ONCE)/gk_trial2: $(ONCE)/gk_trial2.o $(BUILD_DIR)/lib/libewoksys.a
	$(LD) -Ttext=100 $< -o $@ -L$(BUILD_DIR)/lib $(EWOK_LIBC)

trial2-test: $(ONCE)/gk_trial2_profile.inc
	cc -Wall -Wextra -Werror -DGK_TRIAL2 -I$(ONCE) maintenance/test_once.c -o $(ONCE)/test_trial2
	$(ONCE)/test_trial2
